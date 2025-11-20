import numpy as np
from enum import Enum
from typing import Tuple, Optional
from config import sim_config as cfg


class Direction(Enum):
    NORTH = 0
    EAST = 1
    SOUTH = 2
    WEST = 3


class Lane(Enum):
    LEFT = 0         # US/Canada: left lane = oncoming lane
    RIGHT = 1        # US/Canada: right lane = driving lane


class Vehicle:
    def __init__(self, direction: Direction, lane: Lane,
                 spawn_position: Tuple[float, float],
                 color: Tuple[float, float, float]):

        self.id = id(self)
        self.direction = direction
        self.lane = lane

        self.position = np.array(spawn_position, dtype=np.float32)
        self.velocity = 0.0
        self.acceleration = 0.0

        self.color = color
        self.length = cfg.VEHICLE_LENGTH
        self.width = cfg.VEHICLE_WIDTH

        self.waiting_time = 0.0
        self.total_distance = 0.0
        self.has_crossed = False
        self.is_stopped = False

        # Correct heading based on entry direction (right-hand driving)
        self.heading = self._get_heading_angle()

    def _get_heading_angle(self) -> float:
        """
        Heading angle based on direction in a right-hand traffic system.
        NORTH: vehicles move DOWN  (southbound)
        SOUTH: vehicles move UP    (northbound)
        EAST:  vehicles move LEFT  (westbound)
        WEST:  vehicles move RIGHT (eastbound)
        """
        if self.direction == Direction.NORTH:
            return -np.pi / 2      # moving downward
        if self.direction == Direction.SOUTH:
            return np.pi / 2       # moving upward
        if self.direction == Direction.EAST:
            return np.pi            # moving left
        if self.direction == Direction.WEST:
            return 0.0              # moving right

    def update(self, dt: float, target_velocity: float):

        # acceleration logic
        if target_velocity > self.velocity:
            self.acceleration = cfg.ACCELERATION
        elif target_velocity < self.velocity:
            self.acceleration = -cfg.DECELERATION
        else:
            self.acceleration = 0.0

        self.velocity = np.clip(self.velocity + self.acceleration * dt,
                                0.0, cfg.MAX_SPEED)

        # movement
        dx = self.velocity * dt * np.cos(self.heading)
        dy = self.velocity * dt * np.sin(self.heading)
        self.position += np.array([dx, dy])
        self.total_distance += self.velocity * dt

        if self.velocity < 0.5:
            self.waiting_time += dt
            self.is_stopped = True
        else:
            self.is_stopped = False

    def distance_to(self, other: 'Vehicle') -> float:
        return np.linalg.norm(self.position - other.position)

    def should_despawn(self, world_bounds):
        x_min, y_min, x_max, y_max = world_bounds
        x, y = self.position
        margin = 50
        return (x < x_min - margin or x > x_max + margin or
                y < y_min - margin or y > y_max + margin)

    def is_in_intersection(self, intersection_bounds):
        x_min, y_min, x_max, y_max = intersection_bounds
        x, y = self.position
        return x_min <= x <= x_max and y_min <= y <= y_max

    def __repr__(self):
        return f"Vehicle(id={self.id}, dir={self.direction}, lane={self.lane}, pos={self.position})"

    def get_bounding_box(self):
        """
        Returns the 4 rotated corner points of the vehicle for rendering.
        The vehicle is represented as a rectangle of length x width oriented
        along its heading angle.
        """

        L = self.length
        W = self.width
        cx, cy = self.position
        theta = self.heading

        # Half-lengths
        hl = L / 2
        hw = W / 2

        # Rectangle corners before rotation (local vehicle coordinates)
        corners = np.array([
            [+hl, +hw],
            [+hl, -hw],
            [-hl, -hw],
            [-hl, +hw]
        ])

        # Rotation matrix
        R = np.array([
            [np.cos(theta), -np.sin(theta)],
            [np.sin(theta),  np.cos(theta)]
        ])

        # Rotate + translate
        rotated = (R @ corners.T).T
        rotated[:, 0] += cx
        rotated[:, 1] += cy

        return rotated


class VehicleManager:
    def __init__(self):
        self.vehicles = []
        self.total_spawned = 0
        self.total_completed = 0

    def add_vehicle(self, v: Vehicle):
        self.vehicles.append(v)
        self.total_spawned += 1

    def remove_vehicle(self, v: Vehicle):
        if v in self.vehicles:
            self.vehicles.remove(v)
            if v.has_crossed:
                self.total_completed += 1

    def update_all(self, dt, velocity_map):
        for v in self.vehicles[:]:
            v.update(dt, velocity_map.get(v.id, cfg.MAX_SPEED))

    def cleanup_despawned(self, bounds):
        for v in self.vehicles[:]:
            if v.should_despawn(bounds):
                v.has_crossed = True
                self.remove_vehicle(v)

    def get_queue_lengths(self):
        queues = {d: 0 for d in Direction}
        for v in self.vehicles:
            if v.is_stopped:
                queues[v.direction] += 1
        return queues

    def clear(self):
        self.vehicles.clear()
    def get_total_waiting_time(self) -> float:
        """Return cumulative waiting time of all vehicles"""
        return sum(v.waiting_time for v in self.vehicles)

    def get_average_waiting_time(self) -> float:
        """Return average waiting time of all vehicles"""
        if not self.vehicles:
            return 0.0
        return self.get_total_waiting_time() / len(self.vehicles)
    def __iter__(self):
        """Allow iterating directly over vehicles."""
        return iter(self.vehicles)

    def __len__(self):
        """Allow len(vehicle_manager)."""
        return len(self.vehicles)
