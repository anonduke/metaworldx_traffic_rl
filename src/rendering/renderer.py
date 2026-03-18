import random
import pygame
import moderngl
import numpy as np
from typing import Tuple, Optional
import math

from src.environment.intersection import Intersection
from src.environment.vehicle import Direction, Vehicle
from src.environment.traffic_light import LightState
from config import sim_config as cfg, render_config as render_cfg


class TrafficRenderer:
    """
    GPU-accelerated traffic visualization using ModernGL
    Optimized for RTX 4070 with instanced rendering
    """

    def __init__(self, width: int = 1280, height: int = 720):
        """
        Initialize renderer

        Args:
            width: Window width
            height: Window height
        """
        # Initialize Pygame
        pygame.init()
        self.width = width
        self.height = height

        # Create window with OpenGL context
        pygame.display.set_mode(
            (width, height),
            pygame.OPENGL | pygame.DOUBLEBUF
        )
        pygame.display.set_caption("MetaWorldX Traffic Control - RL Agent")

        # Create ModernGL context
        self.ctx = moderngl.create_context()
        self.ctx.enable(moderngl.BLEND)
        self.ctx.blend_func = (
            moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA
        )

        # Camera settings
        self.zoom = 2.5
        self.camera_x = 0.0
        self.camera_y = 0.0

        # Initialize rendering components
        self._init_shaders()
        self._init_buffers()
        self._init_fonts()
        self._init_hud_pipeline()

        # Frame timing
        self.clock = pygame.time.Clock()
        self.fps = cfg.FPS
        self.frame_count = 0

        # UI state
        self.show_info = True
        self.paused = False

        # HUD metrics
        self.last_reward = 0.0  # latest step reward

    def set_last_reward(self, reward: float):
        """Update latest RL reward for HUD display"""
        self.last_reward = float(reward)

    def _init_shaders(self):
        """Initialize shader programs"""
        # Vertex shader for simple colored shapes
        vertex_shader = """
        #version 330

        uniform mat4 projection;
        uniform vec2 camera_offset;

        in vec2 in_position;
        in vec3 in_color;

        out vec3 v_color;

        void main() {
            vec2 pos = in_position - camera_offset;
            gl_Position = projection * vec4(pos, 0.0, 1.0);
            v_color = in_color;
        }
        """

        # Fragment shader
        fragment_shader = """
        #version 330

        in vec3 v_color;
        out vec4 fragColor;

        void main() {
            fragColor = vec4(v_color, 1.0);
        }
        """

        self.program = self.ctx.program(
            vertex_shader=vertex_shader,
            fragment_shader=fragment_shader
        )

        # Set up projection matrix (orthographic)
        self._update_projection()

    def _update_projection(self):
        """Update projection matrix based on zoom and camera"""
        aspect = self.width / self.height
        size = 200.0 / self.zoom

        # Orthographic projection matrix
        left = -size * aspect
        right = size * aspect
        bottom = -size
        top = size
        near = -100.0
        far = 100.0

        projection = np.array([
            [2/(right-left), 0, 0, -(right+left)/(right-left)],
            [0, 2/(top-bottom), 0, -(top+bottom)/(top-bottom)],
            [0, 0, -2/(far-near), -(far+near)/(far-near)],
            [0, 0, 0, 1]
        ], dtype='f4')

        self.program['projection'].write(projection.tobytes())
        self.program['camera_offset'].value = (self.camera_x, self.camera_y)

    def _init_buffers(self):
        """Initialize vertex buffers for rendering"""

        # Buffer large enough for cars + grass + road + lights
        self.max_vertices = 200000

        self.vertex_buffer = self.ctx.buffer(
            reserve=self.max_vertices * 5 * 4
        )

        self.vao = self.ctx.vertex_array(
            self.program,
            [
                (self.vertex_buffer, '2f 3f', 'in_position', 'in_color')
            ]
        )

    def _init_fonts(self):
        """Initialize fonts for text rendering"""
        self.font_large = pygame.font.Font(None, 36)
        self.font_medium = pygame.font.Font(None, 28)
        self.font_small = pygame.font.Font(None, 20)

        # Transparent HUD surface that will be uploaded as a texture
        self.hud_surface = pygame.Surface(
            (self.width, self.height), pygame.SRCALPHA
        ).convert_alpha()

    def _init_hud_pipeline(self):
        """Create shader, quad, and texture placeholder for HUD overlay"""
        hud_vertex_shader = """
        #version 330

        in vec2 in_position;
        in vec2 in_uv;

        out vec2 v_uv;

        void main() {
            v_uv = in_uv;
            gl_Position = vec4(in_position, 0.0, 1.0);
        }
        """

        hud_fragment_shader = """
        #version 330

        uniform sampler2D hud_texture;
        in vec2 v_uv;
        out vec4 fragColor;

        void main() {
            vec4 tex_color = texture(hud_texture, v_uv);
            fragColor = tex_color;
        }
        """

        self.hud_program = self.ctx.program(
            vertex_shader=hud_vertex_shader,
            fragment_shader=hud_fragment_shader
        )

        # Full-screen quad in NDC with UVs
        quad_vertices = np.array([
            #  x,   y,   u,  v
            -1.0, -1.0, 0.0, 0.0,
             1.0, -1.0, 1.0, 0.0,
             1.0,  1.0, 1.0, 1.0,

            -1.0, -1.0, 0.0, 0.0,
             1.0,  1.0, 1.0, 1.0,
            -1.0,  1.0, 0.0, 1.0,
        ], dtype='f4')

        self.hud_vbo = self.ctx.buffer(quad_vertices.tobytes())
        self.hud_vao = self.ctx.vertex_array(
            self.hud_program,
            [(self.hud_vbo, "2f 2f", "in_position", "in_uv")]
        )

        # Texture placeholder; created on first use
        self.hud_texture = None

    def render_frame(self, intersection: Intersection, agent_info: dict = None):
        """Render one frame"""
        self.ctx.clear(0.1, 0.1, 0.1, 1.0)

        # World
        self._render_grass()
        self._render_roads()
        self._render_road_markings()
        self._render_intersection_box()
        self._render_traffic_lights(intersection.traffic_lights)
        self._render_vehicles(intersection.vehicle_manager)

        # HUD overlay
        if self.show_info:
            # Render text into HUD surface
            self._render_ui_overlay(intersection, agent_info)

            # Convert HUD surface to bytes (flipped for OpenGL convention)
            hud_bytes = pygame.image.tostring(self.hud_surface, "RGBA", True)
            w, h = self.hud_surface.get_size()

            # Create or resize texture if needed
            if self.hud_texture is None or self.hud_texture.size != (w, h):
                if self.hud_texture is not None:
                    self.hud_texture.release()
                self.hud_texture = self.ctx.texture((w, h), 4, hud_bytes)
                self.hud_texture.filter = (moderngl.NEAREST, moderngl.NEAREST)
            else:
                # Update texture contents
                self.hud_texture.write(hud_bytes)

            # Bind texture and draw full-screen quad
            self.hud_texture.use(0)
            self.hud_program["hud_texture"].value = 0
            self.hud_vao.render()

        pygame.display.flip()
        self.clock.tick(self.fps)
        self.frame_count += 1

    def _render_roads(self):
        """Render road network with shoulders"""
        road_width = cfg.ROAD_WIDTH
        road_color = render_cfg.ROAD_COLOR
        shoulder_color = (0.25, 0.25, 0.25)
        shoulder_width = 2.0

        vertices = []

        # MAIN ROAD SURFACE
        # North-South road
        vertices.extend([
            [-road_width/2, -300, *road_color],
            [road_width/2, -300, *road_color],
            [road_width/2, 300, *road_color],
            [-road_width/2, -300, *road_color],
            [road_width/2, 300, *road_color],
            [-road_width/2, 300, *road_color],
        ])

        # East-West road
        vertices.extend([
            [-300, -road_width/2, *road_color],
            [300, -road_width/2, *road_color],
            [300, road_width/2, *road_color],
            [-300, -road_width/2, *road_color],
            [300, road_width/2, *road_color],
            [-300, road_width/2, *road_color],
        ])

        # ROAD SHOULDERS
        # North-South shoulders
        vertices.extend([
            # Left shoulder
            [-road_width/2 - shoulder_width, -300, *shoulder_color],
            [-road_width/2, -300, *shoulder_color],
            [-road_width/2, 300, *shoulder_color],
            [-road_width/2 - shoulder_width, -300, *shoulder_color],
            [-road_width/2, 300, *shoulder_color],
            [-road_width/2 - shoulder_width, 300, *shoulder_color],

            # Right shoulder
            [road_width/2, -300, *shoulder_color],
            [road_width/2 + shoulder_width, -300, *shoulder_color],
            [road_width/2 + shoulder_width, 300, *shoulder_color],
            [road_width/2, -300, *shoulder_color],
            [road_width/2 + shoulder_width, 300, *shoulder_color],
            [road_width/2, 300, *shoulder_color],
        ])

        # East-West shoulders
        vertices.extend([
            # Top shoulder
            [-300, road_width/2, *shoulder_color],
            [300, road_width/2, *shoulder_color],
            [300, road_width/2 + shoulder_width, *shoulder_color],
            [-300, road_width/2, *shoulder_color],
            [300, road_width/2 + shoulder_width, *shoulder_color],
            [-300, road_width/2 + shoulder_width, *shoulder_color],

            # Bottom shoulder
            [-300, -road_width/2 - shoulder_width, *shoulder_color],
            [300, -road_width/2 - shoulder_width, *shoulder_color],
            [300, -road_width/2, *shoulder_color],
            [-300, -road_width/2 - shoulder_width, *shoulder_color],
            [300, -road_width/2, *shoulder_color],
            [-300, -road_width/2, *shoulder_color],
        ])

        vertices_np = np.array(vertices, dtype='f4')
        self.vertex_buffer.write(vertices_np.tobytes())
        self.vao.render(moderngl.TRIANGLES, vertices=len(vertices))

    def _render_intersection_box(self):
        """Render intersection center box"""
        size = cfg.INTERSECTION_SIZE / 2
        color = (0.25, 0.25, 0.25)

        vertices = [
            [-size, -size, *color],
            [size, -size, *color],
            [size, size, *color],
            [-size, -size, *color],
            [size, size, *color],
            [-size, size, *color],
        ]

        vertices_np = np.array(vertices, dtype='f4')
        self.vertex_buffer.write(vertices_np.tobytes())
        self.vao.render(moderngl.TRIANGLES, vertices=len(vertices))

    def _render_traffic_lights(self, traffic_lights):
        """Render realistic 3-bulb traffic lights"""
        light_positions = {
            Direction.NORTH: (0, -cfg.INTERSECTION_SIZE/2 - 4),
            Direction.SOUTH: (0, cfg.INTERSECTION_SIZE/2 + 4),
            Direction.EAST: (cfg.INTERSECTION_SIZE/2 + 4, 0),
            Direction.WEST: (-cfg.INTERSECTION_SIZE/2 - 4, 0),
        }

        vertices = []
        bulb_size = 1.2
        spacing = 1.5

        for direction, light in traffic_lights.lights.items():
            cx, cy = light_positions[direction]

            # Vertical arrangement
            positions = [(cx, cy + spacing), (cx, cy), (cx, cy - spacing)]  # R, Y, G
            colors = [
                render_cfg.RED_COLOR if light.state == LightState.RED else render_cfg.LIGHT_OFF_COLOR,
                render_cfg.YELLOW_COLOR if light.state == LightState.YELLOW else render_cfg.LIGHT_OFF_COLOR,
                render_cfg.GREEN_COLOR if light.state == LightState.GREEN else render_cfg.LIGHT_OFF_COLOR,
            ]

            # Black housing
            h_width, h_height = 2.0, 5.5
            vertices.extend([
                [cx - h_width/2, cy - h_height/2, 0.1, 0.1, 0.1],
                [cx + h_width/2, cy - h_height/2, 0.1, 0.1, 0.1],
                [cx + h_width/2, cy + h_height/2, 0.1, 0.1, 0.1],
                [cx - h_width/2, cy - h_height/2, 0.1, 0.1, 0.1],
                [cx + h_width/2, cy + h_height/2, 0.1, 0.1, 0.1],
                [cx - h_width/2, cy + h_height/2, 0.1, 0.1, 0.1],
            ])

            # Draw 3 bulbs
            for (bx, by), color in zip(positions, colors):
                vertices.extend([
                    [bx - bulb_size/2, by - bulb_size/2, *color],
                    [bx + bulb_size/2, by - bulb_size/2, *color],
                    [bx + bulb_size/2, by + bulb_size/2, *color],
                    [bx - bulb_size/2, by - bulb_size/2, *color],
                    [bx + bulb_size/2, by + bulb_size/2, *color],
                    [bx - bulb_size/2, by + bulb_size/2, *color],
                ])

        if vertices:
            vertices_np = np.array(vertices, dtype='f4')
            self.vertex_buffer.write(vertices_np.tobytes())
            self.vao.render(moderngl.TRIANGLES, vertices=len(vertices))

    def _render_vehicles(self, vehicle_manager):
        """Render highly detailed 3D-style vehicles"""
        vertices = []

        for vehicle in vehicle_manager:
            corners = vehicle.get_bounding_box()
            cx, cy = vehicle.position
            theta = vehicle.heading

            # Color variations for 3D effect
            body_color = vehicle.color
            highlight = (min(1.0, body_color[0] * 1.3),
                         min(1.0, body_color[1] * 1.3),
                         min(1.0, body_color[2] * 1.3))
            shadow = (body_color[0] * 0.5, body_color[1] * 0.5, body_color[2] * 0.5)
            dark_shadow = (body_color[0] * 0.3, body_color[1] * 0.3, body_color[2] * 0.3)

            # === MAIN CAR BODY ===
            vertices.extend([
                [*corners[0], *body_color],
                [*corners[1], *body_color],
                [*corners[2], *body_color],
                [*corners[0], *body_color],
                [*corners[2], *body_color],
                [*corners[3], *body_color],
            ])

            # === ROOF/TOP HIGHLIGHT (lighter) ===
            roof_inset = 0.3
            roof_corners = [
                [corners[0][0] + roof_inset * np.cos(theta + np.pi/2),
                 corners[0][1] + roof_inset * np.sin(theta + np.pi/2)],
                [corners[1][0] + roof_inset * np.cos(theta + np.pi/2),
                 corners[1][1] + roof_inset * np.sin(theta + np.pi/2)],
                [corners[2][0] - roof_inset * np.cos(theta + np.pi/2),
                 corners[2][1] - roof_inset * np.sin(theta + np.pi/2)],
                [corners[3][0] - roof_inset * np.cos(theta + np.pi/2),
                 corners[3][1] - roof_inset * np.sin(theta + np.pi/2)],
            ]

            vertices.extend([
                [*roof_corners[0], *highlight],
                [*roof_corners[1], *highlight],
                [*roof_corners[2], *highlight],
                [*roof_corners[0], *highlight],
                [*roof_corners[2], *highlight],
                [*roof_corners[3], *highlight],
            ])

            # === WINDSHIELD (front 30%) ===
            windshield_color = (0.4, 0.5, 0.7, 0.6)  # Blue-tinted glass
            front_len = vehicle.length * 0.35

            cos_t = np.cos(theta)
            sin_t = np.sin(theta)

            # Front windshield
            front_center_x = cx + cos_t * vehicle.length * 0.25
            front_center_y = cy + sin_t * vehicle.length * 0.25

            ws_w = vehicle.width * 0.7
            vertices.extend([
                [front_center_x - sin_t * ws_w/2, front_center_y + cos_t * ws_w/2, *windshield_color[:3]],
                [front_center_x + sin_t * ws_w/2, front_center_y - cos_t * ws_w/2, *windshield_color[:3]],
                [front_center_x + cos_t * 0.8 + sin_t * ws_w/2,
                 front_center_y + sin_t * 0.8 - cos_t * ws_w/2, *windshield_color[:3]],
                [front_center_x - sin_t * ws_w/2, front_center_y + cos_t * ws_w/2, *windshield_color[:3]],
                [front_center_x + cos_t * 0.8 + sin_t * ws_w/2,
                 front_center_y + sin_t * 0.8 - cos_t * ws_w/2, *windshield_color[:3]],
                [front_center_x + cos_t * 0.8 - sin_t * ws_w/2,
                 front_center_y + sin_t * 0.8 + cos_t * ws_w/2, *windshield_color[:3]],
            ])

            # === HEADLIGHTS (white/yellow) ===
            headlight_color = (1.0, 1.0, 0.9)
            hl_size = 0.4
            hl_offset_x = vehicle.length * 0.45
            hl_offset_y = vehicle.width * 0.35

            # Left headlight
            hl_x = cx + cos_t * hl_offset_x - sin_t * hl_offset_y
            hl_y = cy + sin_t * hl_offset_x + cos_t * hl_offset_y
            vertices.extend([
                [hl_x - hl_size/2, hl_y - hl_size/2, *headlight_color],
                [hl_x + hl_size/2, hl_y - hl_size/2, *headlight_color],
                [hl_x + hl_size/2, hl_y + hl_size/2, *headlight_color],
                [hl_x - hl_size/2, hl_y - hl_size/2, *headlight_color],
                [hl_x + hl_size/2, hl_y + hl_size/2, *headlight_color],
                [hl_x - hl_size/2, hl_y + hl_size/2, *headlight_color],
            ])

            # Right headlight
            hl_x = cx + cos_t * hl_offset_x + sin_t * hl_offset_y
            hl_y = cy + sin_t * hl_offset_x - cos_t * hl_offset_y
            vertices.extend([
                [hl_x - hl_size/2, hl_y - hl_size/2, *headlight_color],
                [hl_x + hl_size/2, hl_y - hl_size/2, *headlight_color],
                [hl_x + hl_size/2, hl_y + hl_size/2, *headlight_color],
                [hl_x - hl_size/2, hl_y - hl_size/2, *headlight_color],
                [hl_x + hl_size/2, hl_y + hl_size/2, *headlight_color],
                [hl_x - hl_size/2, hl_y + hl_size/2, *headlight_color],
            ])

            # === TAIL LIGHTS (red) ===
            taillight_color = (0.9, 0.1, 0.1)
            tl_offset_x = -vehicle.length * 0.45

            # Left tail light
            tl_x = cx + cos_t * tl_offset_x - sin_t * hl_offset_y
            tl_y = cy + sin_t * tl_offset_x + cos_t * hl_offset_y
            vertices.extend([
                [tl_x - hl_size/2, tl_y - hl_size/2, *taillight_color],
                [tl_x + hl_size/2, tl_y - hl_size/2, *taillight_color],
                [tl_x + hl_size/2, tl_y + hl_size/2, *taillight_color],
                [tl_x - hl_size/2, tl_y - hl_size/2, *taillight_color],
                [tl_x + hl_size/2, tl_y + hl_size/2, *taillight_color],
                [tl_x - hl_size/2, tl_y + hl_size/2, *taillight_color],
            ])

            # Right tail light
            tl_x = cx + cos_t * tl_offset_x + sin_t * hl_offset_y
            tl_y = cy + sin_t * tl_offset_x - cos_t * hl_offset_y
            vertices.extend([
                [tl_x - hl_size/2, tl_y - hl_size/2, *taillight_color],
                [tl_x + hl_size/2, tl_y - hl_size/2, *taillight_color],
                [tl_x + hl_size/2, tl_y + hl_size/2, *taillight_color],
                [tl_x - hl_size/2, tl_y - hl_size/2, *taillight_color],
                [tl_x + hl_size/2, tl_y + hl_size/2, *taillight_color],
                [tl_x - hl_size/2, tl_y + hl_size/2, *taillight_color],
            ])

            # === WHEELS (4 detailed wheels) ===
            wheel_color = (0.1, 0.1, 0.1)
            rim_color = (0.6, 0.6, 0.6)
            wheel_width = 0.5
            wheel_length = 0.8
            wheel_offset_x = vehicle.length * 0.35
            wheel_offset_y = vehicle.width * 0.45

            wheel_positions = [
                (wheel_offset_x, wheel_offset_y),    # Front-left
                (wheel_offset_x, -wheel_offset_y),   # Front-right
                (-wheel_offset_x, wheel_offset_y),   # Rear-left
                (-wheel_offset_x, -wheel_offset_y),  # Rear-right
            ]

            for wx_local, wy_local in wheel_positions:
                wx = cx + cos_t * wx_local - sin_t * wy_local
                wy = cy + sin_t * wx_local + cos_t * wy_local

                # Tire (black)
                vertices.extend([
                    [wx - wheel_length/2, wy - wheel_width/2, *wheel_color],
                    [wx + wheel_length/2, wy - wheel_width/2, *wheel_color],
                    [wx + wheel_length/2, wy + wheel_width/2, *wheel_color],
                    [wx - wheel_length/2, wy - wheel_width/2, *wheel_color],
                    [wx + wheel_length/2, wy + wheel_width/2, *wheel_color],
                    [wx - wheel_length/2, wy + wheel_width/2, *wheel_color],
                ])

                # Rim (gray center)
                rim_size = 0.3
                vertices.extend([
                    [wx - rim_size/2, wy - rim_size/2, *rim_color],
                    [wx + rim_size/2, wy - rim_size/2, *rim_color],
                    [wx + rim_size/2, wy + rim_size/2, *rim_color],
                    [wx - rim_size/2, wy - rim_size/2, *rim_color],
                    [wx + rim_size/2, wy + rim_size/2, *rim_color],
                    [wx - rim_size/2, wy + rim_size/2, *rim_color],
                ])

            # === SIDE SHADOWS (depth effect) ===
            vertices.extend([
                [*corners[1], *shadow],
                [*corners[2], *dark_shadow],
                [cx, cy, *shadow],
            ])

            vertices.extend([
                [*corners[2], *dark_shadow],
                [*corners[3], *shadow],
                [cx, cy, *shadow],
            ])

        if vertices:
            vertices_np = np.array(vertices, dtype='f4')
            self.vertex_buffer.write(vertices_np.tobytes())
            self.vao.render(moderngl.TRIANGLES, vertices=len(vertices))

    def _render_ui_overlay(self, intersection: Intersection, agent_info: dict):
        """Render UI information overlay"""
        # Clear HUD surface each frame (transparent)
        self.hud_surface.fill((0, 0, 0, 0))

        # Get metrics from environment
        metrics = intersection.get_metrics()

        y_offset = 10

        # Title
        self._render_text(
            "MetaWorldX Smart Traffic Control",
            (10, y_offset),
            self.font_large,
            (255, 255, 255)
        )
        y_offset += 40

        # Your requested HUD lines
        hud_lines = [
            f"Reward: {self.last_reward:.2f}",
            f"Avg Wait: {metrics['avg_waiting_time']:.2f}s",
            f"Queue N/S/E/W: {metrics['queue_lengths']}",
            f"Throughput: {metrics['throughput']}",
            f"Rate: {metrics['throughput_rate']:.1f} veh/min",
            f"Switches: {metrics['total_switches']}",
            f"Phase: {metrics['current_phase']}",
        ]

        for text in hud_lines:
            self._render_text(text, (10, y_offset), self.font_medium, (200, 200, 200))
            y_offset += 26

        # Agent info (optional)
        if agent_info:
            y_offset += 10
            self._render_text("Agent Info:", (10, y_offset), self.font_medium, (100, 200, 255))
            y_offset += 26

            agent_texts = [
                f"Episode: {agent_info.get('episode', 0)}",
                f"Step: {agent_info.get('step', 0)}",
                f"Episode Reward: {agent_info.get('episode_reward', 0):.2f}",
                f"Epsilon: {agent_info.get('epsilon', 0):.3f}",
            ]

            for text in agent_texts:
                self._render_text(text, (10, y_offset), self.font_small, (180, 180, 180))
                y_offset += 22

        # Controls (bottom-left)
        y_offset = self.height - 100
        controls = [
            "Controls:",
            "SPACE - Pause/Resume",
            "I - Toggle Info",
            "Q - Quit"
        ]

        for text in controls:
            self._render_text(text, (10, y_offset), self.font_small, (180, 180, 180))
            y_offset += 22

    def _render_text(self, text: str, position: Tuple[int, int],
                     font: pygame.font.Font, color: Tuple[int, int, int]):
        """Render text onto the HUD surface using Pygame font"""
        # Font.render creates a new Surface with the text that we then blit. [web:13][web:17]
        text_surface = font.render(text, True, color)
        self.hud_surface.blit(text_surface, position)

    def handle_events(self) -> bool:
        """
        Handle pygame events

        Returns:
            False if should quit, True otherwise
        """
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                return False

            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_q or event.key == pygame.K_ESCAPE:
                    return False
                elif event.key == pygame.K_SPACE:
                    self.paused = not self.paused
                elif event.key == pygame.K_i:
                    self.show_info = not self.show_info
                elif event.key == pygame.K_EQUALS or event.key == pygame.K_PLUS:
                    self.zoom = min(self.zoom * 1.2, 10.0)
                    self._update_projection()
                elif event.key == pygame.K_MINUS:
                    self.zoom = max(self.zoom / 1.2, 0.5)
                    self._update_projection()

        return True

    def close(self):
        """Clean up resources"""
        self.ctx.release()
        pygame.quit()

    def _render_road_markings(self):
        """Render realistic road markings - dashed center line and solid edge lines"""
        vertices = []

        road_width = cfg.ROAD_WIDTH
        dash_length = 3.0
        dash_gap = 6.0
        dash_width = 0.15

        # ===== WHITE DASHED CENTER LINES =====
        center_offset = 0.15

        # VERTICAL ROAD - White dashed center line
        y = -300
        while y < 300:
            # Skip intersection area
            if not (-cfg.INTERSECTION_SIZE/2 - 10 < y < cfg.INTERSECTION_SIZE/2 + 10):
                vertices.extend([
                    [-center_offset, y, *render_cfg.LANE_DIVIDER_COLOR],
                    [center_offset, y, *render_cfg.LANE_DIVIDER_COLOR],
                    [center_offset, y + dash_length, *render_cfg.LANE_DIVIDER_COLOR],
                    [-center_offset, y, *render_cfg.LANE_DIVIDER_COLOR],
                    [center_offset, y + dash_length, *render_cfg.LANE_DIVIDER_COLOR],
                    [-center_offset, y + dash_length, *render_cfg.LANE_DIVIDER_COLOR],
                ])
            y += dash_length + dash_gap

        # HORIZONTAL ROAD - White dashed center line
        x = -300
        while x < 300:
            if not (-cfg.INTERSECTION_SIZE/2 - 10 < x < cfg.INTERSECTION_SIZE/2 + 10):
                vertices.extend([
                    [x, -center_offset, *render_cfg.LANE_DIVIDER_COLOR],
                    [x + dash_length, -center_offset, *render_cfg.LANE_DIVIDER_COLOR],
                    [x + dash_length, center_offset, *render_cfg.LANE_DIVIDER_COLOR],
                    [x, -center_offset, *render_cfg.LANE_DIVIDER_COLOR],
                    [x + dash_length, center_offset, *render_cfg.LANE_DIVIDER_COLOR],
                    [x, center_offset, *render_cfg.LANE_DIVIDER_COLOR],
                ])
            x += dash_length + dash_gap

        # ===== YELLOW SOLID EDGE LINES =====
        shoulder_width = 0.3

        # Vertical road edges - SOLID YELLOW
        for side in [-road_width/2, road_width/2]:
            vertices.extend([
                [side - shoulder_width/2, -300, *render_cfg.LANE_MARKING_COLOR],
                [side + shoulder_width/2, -300, *render_cfg.LANE_MARKING_COLOR],
                [side + shoulder_width/2, -cfg.INTERSECTION_SIZE/2 - 10, *render_cfg.LANE_MARKING_COLOR],
                [side - shoulder_width/2, -300, *render_cfg.LANE_MARKING_COLOR],
                [side + shoulder_width/2, -cfg.INTERSECTION_SIZE/2 - 10, *render_cfg.LANE_MARKING_COLOR],
                [side - shoulder_width/2, -cfg.INTERSECTION_SIZE/2 - 10, *render_cfg.LANE_MARKING_COLOR],
            ])

            vertices.extend([
                [side - shoulder_width/2, cfg.INTERSECTION_SIZE/2 + 10, *render_cfg.LANE_MARKING_COLOR],
                [side + shoulder_width/2, cfg.INTERSECTION_SIZE/2 + 10, *render_cfg.LANE_MARKING_COLOR],
                [side + shoulder_width/2, 300, *render_cfg.LANE_MARKING_COLOR],
                [side - shoulder_width/2, cfg.INTERSECTION_SIZE/2 + 10, *render_cfg.LANE_MARKING_COLOR],
                [side + shoulder_width/2, 300, *render_cfg.LANE_MARKING_COLOR],
                [side - shoulder_width/2, 300, *render_cfg.LANE_MARKING_COLOR],
            ])

        # Horizontal road edges - SOLID YELLOW
        for side in [-road_width/2, road_width/2]:
            vertices.extend([
                [-300, side - shoulder_width/2, *render_cfg.LANE_MARKING_COLOR],
                [-cfg.INTERSECTION_SIZE/2 - 10, side - shoulder_width/2, *render_cfg.LANE_MARKING_COLOR],
                [-cfg.INTERSECTION_SIZE/2 - 10, side + shoulder_width/2, *render_cfg.LANE_MARKING_COLOR],
                [-300, side - shoulder_width/2, *render_cfg.LANE_MARKING_COLOR],
                [-cfg.INTERSECTION_SIZE/2 - 10, side + shoulder_width/2, *render_cfg.LANE_MARKING_COLOR],
                [-300, side + shoulder_width/2, *render_cfg.LANE_MARKING_COLOR],
            ])

            vertices.extend([
                [cfg.INTERSECTION_SIZE/2 + 10, side - shoulder_width/2, *render_cfg.LANE_MARKING_COLOR],
                [300, side - shoulder_width/2, *render_cfg.LANE_MARKING_COLOR],
                [300, side + shoulder_width/2, *render_cfg.LANE_MARKING_COLOR],
                [cfg.INTERSECTION_SIZE/2 + 10, side - shoulder_width/2, *render_cfg.LANE_MARKING_COLOR],
                [300, side + shoulder_width/2, *render_cfg.LANE_MARKING_COLOR],
                [cfg.INTERSECTION_SIZE/2 + 10, side + shoulder_width/2, *render_cfg.LANE_MARKING_COLOR],
            ])

        # CROSSWALKS (zebra stripes)
        self._render_crosswalk(vertices)

        if vertices:
            vertices_np = np.array(vertices, dtype='f4')
            self.vertex_buffer.write(vertices_np.tobytes())
            self.vao.render(moderngl.TRIANGLES, vertices=len(vertices))

    def _render_crosswalk(self, vertices):
        """Add crosswalk stripes"""
        stripe_width = 0.5
        stripe_gap = 0.5
        crosswalk_width = cfg.ROAD_WIDTH + 1.0

        stop_line_offset = cfg.INTERSECTION_SIZE/2 + 2.0

        # North crosswalk
        x = -crosswalk_width/2
        while x < crosswalk_width/2:
            vertices.extend([
                [x, -stop_line_offset - 3, *render_cfg.CROSSWALK_COLOR],
                [x + stripe_width, -stop_line_offset - 3, *render_cfg.CROSSWALK_COLOR],
                [x + stripe_width, -stop_line_offset, *render_cfg.CROSSWALK_COLOR],
                [x, -stop_line_offset - 3, *render_cfg.CROSSWALK_COLOR],
                [x + stripe_width, -stop_line_offset, *render_cfg.CROSSWALK_COLOR],
                [x, -stop_line_offset, *render_cfg.CROSSWALK_COLOR],
            ])
            x += stripe_width + stripe_gap

        # South crosswalk
        x = -crosswalk_width/2
        while x < crosswalk_width/2:
            vertices.extend([
                [x, stop_line_offset, *render_cfg.CROSSWALK_COLOR],
                [x + stripe_width, stop_line_offset, *render_cfg.CROSSWALK_COLOR],
                [x + stripe_width, stop_line_offset + 3, *render_cfg.CROSSWALK_COLOR],
                [x, stop_line_offset, *render_cfg.CROSSWALK_COLOR],
                [x + stripe_width, stop_line_offset + 3, *render_cfg.CROSSWALK_COLOR],
                [x, stop_line_offset + 3, *render_cfg.CROSSWALK_COLOR],
            ])
            x += stripe_width + stripe_gap

        # East crosswalk
        y = -crosswalk_width/2
        while y < crosswalk_width/2:
            vertices.extend([
                [stop_line_offset, y, *render_cfg.CROSSWALK_COLOR],
                [stop_line_offset + 3, y, *render_cfg.CROSSWALK_COLOR],
                [stop_line_offset + 3, y + stripe_width, *render_cfg.CROSSWALK_COLOR],
                [stop_line_offset, y, *render_cfg.CROSSWALK_COLOR],
                [stop_line_offset + 3, y + stripe_width, *render_cfg.CROSSWALK_COLOR],
                [stop_line_offset, y + stripe_width, *render_cfg.CROSSWALK_COLOR],
            ])
            y += stripe_width + stripe_gap

        # West crosswalk
        y = -crosswalk_width/2
        while y < crosswalk_width/2:
            vertices.extend([
                [-stop_line_offset - 3, y, *render_cfg.CROSSWALK_COLOR],
                [-stop_line_offset, y, *render_cfg.CROSSWALK_COLOR],
                [-stop_line_offset, y + stripe_width, *render_cfg.CROSSWALK_COLOR],
                [-stop_line_offset - 3, y, *render_cfg.CROSSWALK_COLOR],
                [-stop_line_offset, y + stripe_width, *render_cfg.CROSSWALK_COLOR],
                [-stop_line_offset - 3, y + stripe_width, *render_cfg.CROSSWALK_COLOR],
            ])
            y += stripe_width + stripe_gap

    def _render_grass(self):
        """Render grass areas starting after road shoulders"""
        grass_color = (0.2, 0.6, 0.2)
        road_edge = cfg.ROAD_WIDTH/2 + 2.0  # Road + shoulder

        vertices = []
        world_size = 300

        # Top-left grass
        vertices.extend([
            [-world_size, road_edge, *grass_color],
            [-road_edge, road_edge, *grass_color],
            [-road_edge, world_size, *grass_color],
            [-world_size, road_edge, *grass_color],
            [-road_edge, world_size, *grass_color],
            [-world_size, world_size, *grass_color],
        ])

        # Top-right grass
        vertices.extend([
            [road_edge, road_edge, *grass_color],
            [world_size, road_edge, *grass_color],
            [world_size, world_size, *grass_color],
            [road_edge, road_edge, *grass_color],
            [world_size, world_size, *grass_color],
            [road_edge, world_size, *grass_color],
        ])

        # Bottom-left grass
        vertices.extend([
            [-world_size, -world_size, *grass_color],
            [-road_edge, -world_size, *grass_color],
            [-road_edge, -road_edge, *grass_color],
            [-world_size, -world_size, *grass_color],
            [-road_edge, -road_edge, *grass_color],
            [-world_size, -road_edge, *grass_color],
        ])

        # Bottom-right grass
        vertices.extend([
            [road_edge, -world_size, *grass_color],
            [world_size, -world_size, *grass_color],
            [world_size, -road_edge, *grass_color],
            [road_edge, -world_size, *grass_color],
            [world_size, -road_edge, *grass_color],
            [road_edge, -road_edge, *grass_color],
        ])

        # Grass strips between shoulder and intersection
        vertices.extend([
            [-road_edge, road_edge, *grass_color],
            [road_edge, road_edge, *grass_color],
            [road_edge, world_size, *grass_color],
            [-road_edge, road_edge, *grass_color],
            [road_edge, world_size, *grass_color],
            [-road_edge, world_size, *grass_color],

            [-road_edge, -world_size, *grass_color],
            [road_edge, -world_size, *grass_color],
            [road_edge, -road_edge, *grass_color],
            [-road_edge, -world_size, *grass_color],
            [road_edge, -road_edge, *grass_color],
            [-road_edge, -road_edge, *grass_color],

            [-world_size, -road_edge, *grass_color],
            [-road_edge, -road_edge, *grass_color],
            [-road_edge, road_edge, *grass_color],
            [-world_size, -road_edge, *grass_color],
            [-road_edge, road_edge, *grass_color],
            [-world_size, road_edge, *grass_color],

            [road_edge, -road_edge, *grass_color],
            [world_size, -road_edge, *grass_color],
            [world_size, road_edge, *grass_color],
            [road_edge, -road_edge, *grass_color],
            [world_size, road_edge, *grass_color],
            [road_edge, road_edge, *grass_color],
        ])

        if vertices:
            vertices_np = np.array(vertices, dtype='f4')
            self.vertex_buffer.write(vertices_np.tobytes())
            self.vao.render(moderngl.TRIANGLES, vertices=len(vertices))
