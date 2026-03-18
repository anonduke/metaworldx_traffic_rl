import numpy as np
from typing import Dict, Tuple
from .vehicle import Vehicle, VehicleManager, Direction, Lane
from .traffic_light import TrafficLightController
from config import sim_config as cfg, render_config as render_cfg

class Intersection:
    def __init__(self):
        self.traffic_lights = TrafficLightController()
        self.vehicle_manager = VehicleManager()
        
        # Spawn timer per direction
        self.spawn_timers = {d: 0.0 for d in Direction}
        self.spawn_intervals = {d: self._get_spawn_interval() for d in Direction}
        
        # Intersection geometry
        self.center = np.array([0.0, 0.0])
        self.size = cfg.INTERSECTION_SIZE
        self.stop_lines = self._compute_stop_lines()
        
        self.total_throughput = 0
        self.simulation_time = 0.0
        
        # ONE-WAY LANES: Each direction uses only ONE specific lane
        # ONE-WAY LANES: Each direction uses specific lane to avoid head-on collision
        # RIGHT-HAND TRAFFIC: Stay on right side of your direction
        self.direction_lane_map = {
            Direction.NORTH: Lane.LEFT,    # Moving DOWN, use left lane (west side of vertical road)
            Direction.SOUTH: Lane.RIGHT,   # Moving UP, use right lane (east side of vertical road)
            Direction.EAST: Lane.RIGHT,    # Moving LEFT, use right lane (south side of horizontal road)
            Direction.WEST: Lane.LEFT,     # Moving RIGHT, use left lane (north side of horizontal road)
        }

    # --------------------------------------------------------
    # SPAWNING
    # --------------------------------------------------------
    
    def _get_spawn_interval(self):
        return np.random.exponential(1.0 / cfg.SPAWN_RATE)
    
    def _compute_stop_lines(self):
        half = cfg.INTERSECTION_SIZE / 2
        offset = 10
        return {
            Direction.NORTH: half + offset,   # cars moving DOWN stop here
            Direction.SOUTH: -half - offset,  # cars moving UP stop here
            Direction.EAST: half + offset,    # cars moving LEFT stop here
            Direction.WEST: -half - offset,   # cars moving RIGHT stop here
        }
    
    def _get_spawn_position(self, direction: Direction, lane: Lane) -> Tuple[float, float]:
        lane_offset = (lane.value - 0.5) * cfg.LANE_WIDTH
        spawn_dist = 200.0
        
        if direction == Direction.NORTH:  # spawn ABOVE, move DOWN
            return (lane_offset, spawn_dist)  # CHANGED: positive spawn_dist
        if direction == Direction.SOUTH:  # spawn BELOW, move UP
            return (lane_offset, -spawn_dist)  # CHANGED: negative spawn_dist
        if direction == Direction.EAST:   # spawn RIGHT side, move LEFT
            return (spawn_dist, lane_offset)
        if direction == Direction.WEST:   # spawn LEFT side, move RIGHT
            return (-spawn_dist, lane_offset)
        
    def _spawn_vehicle(self, direction: Direction):
        if len(self.vehicle_manager.vehicles) >= cfg.MAX_VEHICLES:
            return
        
        # Use FIXED lane for each direction (one-way traffic)
        lane = self.direction_lane_map[direction]
        position = self._get_spawn_position(direction, lane)
        color = render_cfg.VEHICLE_COLORS[
            np.random.randint(len(render_cfg.VEHICLE_COLORS))
        ]
        
        vehicle = Vehicle(direction, lane, position, color)
        self.vehicle_manager.add_vehicle(vehicle)

    # --------------------------------------------------------
    # MAIN UPDATE LOOP
    # --------------------------------------------------------
    
    def update(self, dt: float):
        self.simulation_time += dt
        self.traffic_lights.update(dt)
        
        # Spawn logic
        for d in Direction:
            self.spawn_timers[d] += dt
            if self.spawn_timers[d] >= self.spawn_intervals[d]:
                self._spawn_vehicle(d)
                self.spawn_timers[d] = 0.0
                self.spawn_intervals[d] = self._get_spawn_interval()
        
        # Compute target velocities for each vehicle
        velocity_map = self._compute_target_velocities()
        
        # Update vehicles
        self.vehicle_manager.update_all(dt, velocity_map)
        
        # Cleanup
        bounds = (-300, -300, 300, 300)
        self.vehicle_manager.cleanup_despawned(bounds)
        
        self.total_throughput = self.vehicle_manager.total_completed

    # --------------------------------------------------------
    # VEHICLE LOGIC
    # --------------------------------------------------------
    
    def _compute_target_velocities(self) -> Dict[int, float]:
        vmap = {}
        ix_min = -self.size / 2
        ix_max = +self.size / 2
        intersection_bounds = (ix_min, ix_min, ix_max, ix_max)
        
        for v in self.vehicle_manager.vehicles:
            target = cfg.MAX_SPEED
            
            # Check if vehicle has passed the stop line (already committed)
            passed_stop_line = self._has_passed_stop_line(v)
            in_intersection = v.is_in_intersection(intersection_bounds)
            
            # Red light logic - ONLY applies BEFORE the stop line
            if not passed_stop_line:
                if not self.traffic_lights.can_direction_pass(v.direction):
                    if self._approaching_stop_line(v):
                        target = 0.0
            
            # COLLISION AVOIDANCE - but allow clearing intersection
            ahead = self._vehicle_ahead_same_lane(v)
            if ahead:
                # If THIS vehicle is in intersection, ignore collision detection
                # This allows it to clear the intersection
                if not in_intersection:
                    dist = self._actual_distance_ahead(v, ahead)
                    
                    critical_distance = cfg.SAFE_DISTANCE + v.length
                    warning_distance = critical_distance * 3.0
                    
                    if dist < critical_distance:
                        target = 0.0  # EMERGENCY STOP
                    elif dist < warning_distance:
                        ratio = (dist - critical_distance) / (warning_distance - critical_distance)
                        target = min(target, ahead.velocity * ratio)
                else:
                    # Vehicle is IN intersection - only stop if VERY close
                    dist = self._actual_distance_ahead(v, ahead)
                    if dist < 2.0:  # Emergency only if less than 2m
                        target = 0.0
            
            # Mark crossing when entering intersection
            if not v.has_crossed and in_intersection:
                v.has_crossed = True
            
            vmap[v.id] = target
        
        return vmap
    
    def _approaching_stop_line(self, v: Vehicle) -> bool:
        d = v.direction
        x, y = v.position
        s = self.stop_lines[d]
        threshold = 30.0  # Increased from 25 to give more stopping distance
        
        if d == Direction.NORTH:    # moving DOWN
            return (y < s) and (y > s - threshold)
        if d == Direction.SOUTH:    # moving UP
            return (y > s) and (y < s + threshold)
        if d == Direction.EAST:     # moving LEFT
            return (x > s) and (x < s + threshold)
        if d == Direction.WEST:     # moving RIGHT
            return (x < s) and (x > s - threshold)
        
        return False
    
    def _vehicle_ahead_same_lane(self, v: Vehicle):
        """
        Find vehicle ahead in the same lane & same direction.
        """
        best = None
        best_dist = 9999
        
        for other in self.vehicle_manager.vehicles:
            if other is v:
                continue
            if other.direction != v.direction:
                continue
            if other.lane != v.lane:
                continue
            
            # Determine if "other" is ahead of v
            ahead = False
            dist = 0
            
            if v.direction == Direction.NORTH:  # moving DOWN
                if other.position[1] < v.position[1]:  # other is below (ahead)
                    dist = v.position[1] - other.position[1]
                    ahead = True
            elif v.direction == Direction.SOUTH:  # moving UP
                if other.position[1] > v.position[1]:  # other is above (ahead)
                    dist = other.position[1] - v.position[1]
                    ahead = True
            elif v.direction == Direction.EAST:  # moving LEFT
                if other.position[0] < v.position[0]:  # other is left (ahead)
                    dist = v.position[0] - other.position[0]
                    ahead = True
            elif v.direction == Direction.WEST:  # moving RIGHT
                if other.position[0] > v.position[0]:  # other is right (ahead)
                    dist = other.position[0] - v.position[0]
                    ahead = True
            
            if ahead and dist < best_dist:
                best_dist = dist
                best = other
        
        return best

    # --------------------------------------------------------
    # RL SUPPORT
    # --------------------------------------------------------
    
    def get_state_vector(self):
        """
        Exact same state vector format as your current RL (20 dims):
        - traffic light state
        - queue lengths
        - waiting times
        - approaching vehicles
        - global stats
        """
        light_state = self.traffic_lights.get_state_vector()
        
        queues = self.vehicle_manager.get_queue_lengths()
        queue_features = [queues[d] / 20.0 for d in Direction]
        
        waiting_times = {d: 0.0 for d in Direction}
        waiting_counts = {d: 0 for d in Direction}
        for v in self.vehicle_manager.vehicles:
            if v.is_stopped:
                waiting_times[v.direction] += v.waiting_time
                waiting_counts[v.direction] += 1
        
        avg_waiting = [
            waiting_times[d] / max(1, waiting_counts[d]) / 60.0
            for d in Direction
        ]
        
        approaching = {d: 0 for d in Direction}
        for v in self.vehicle_manager.vehicles:
            if np.linalg.norm(v.position - self.center) < 50 and not v.has_crossed:
                approaching[v.direction] += 1
        
        approaching_features = [approaching[d] / 10.0 for d in Direction]
        
        total_vehicles = len(self.vehicle_manager.vehicles) / cfg.MAX_VEHICLES
        throughput_rate = self.total_throughput / max(self.simulation_time, 1) / 1.0
        
        return np.array(
            light_state
            + queue_features
            + avg_waiting
            + approaching_features
            + [total_vehicles, throughput_rate],
            dtype=np.float32,
        )
    
    def calculate_reward(self):
        from config import rl_config as rlc
        
        # Normalize metrics
        wait = self.vehicle_manager.get_average_waiting_time()  # Use average, not total
        q = sum(self.vehicle_manager.get_queue_lengths().values()) / 4.0  # Average queue
        throughput_rate = self.total_throughput / max(self.simulation_time, 1.0) * 60.0
        
        reward = (
            rlc.REWARD_WAIT_TIME_WEIGHT * wait +
            rlc.REWARD_QUEUE_WEIGHT * q +
            rlc.REWARD_THROUGHPUT_WEIGHT * (throughput_rate / 20.0) +  # Normalize
            rlc.REWARD_SWITCH_PENALTY * (self.traffic_lights.total_switches / 100.0)  # Normalize
        )
        
        return reward
    
    def reset(self):
        self.traffic_lights.reset()
        self.vehicle_manager.clear()
        self.spawn_timers = {d: 0.0 for d in Direction}
        self.spawn_intervals = {d: self._get_spawn_interval() for d in Direction}
        self.total_throughput = 0
        self.simulation_time = 0.0
    
    def get_metrics(self) -> Dict:
        """Return current performance metrics for logging / info dict"""
        queues = self.vehicle_manager.get_queue_lengths()
        avg_wait = self.vehicle_manager.get_average_waiting_time()
        total_wait = self.vehicle_manager.get_total_waiting_time()
        
        return {
            "total_vehicles": len(self.vehicle_manager.vehicles),
            "avg_waiting_time": avg_wait,
            "total_waiting_time": total_wait,
            "queue_lengths": queues,
            "throughput": self.total_throughput,
            "throughput_rate": (
                self.total_throughput / max(self.simulation_time, 1.0) * 60.0
            ),  # vehicles/minute
            "total_switches": self.traffic_lights.total_switches,
            "current_phase": self.traffic_lights.get_current_phase_name(),
            "simulation_time": self.simulation_time,
        }

    def _distance_to_stop_line(self, v: Vehicle) -> float:
        """Calculate actual distance to stop line"""
        d = v.direction
        x, y = v.position
        s = self.stop_lines[d]
        
        if d == Direction.NORTH:
            return abs(y - s)
        elif d == Direction.SOUTH:
            return abs(y - s)
        elif d == Direction.EAST:
            return abs(x - s)
        elif d == Direction.WEST:
            return abs(x - s)
        return 999

    def _actual_distance_ahead(self, v: Vehicle, ahead: Vehicle) -> float:
        """Calculate real bumper-to-bumper distance"""
        if v.direction == Direction.NORTH:
            return v.position[1] - ahead.position[1] - ahead.length/2 - v.length/2
        elif v.direction == Direction.SOUTH:
            return ahead.position[1] - v.position[1] - ahead.length/2 - v.length/2
        elif v.direction == Direction.EAST:
            return v.position[0] - ahead.position[0] - ahead.length/2 - v.length/2
        elif v.direction == Direction.WEST:
            return ahead.position[0] - v.position[0] - ahead.length/2 - v.length/2
        return 999
    
    # def _has_passed_stop_line(self, v: Vehicle) -> bool:
    #     """Check if vehicle has already passed its stop line (committed to intersection)"""
    #     d = v.direction
    #     x, y = v.position
    #     s = self.stop_lines[d]
        
    #     if d == Direction.NORTH:    # moving DOWN, stop line below spawn
    #         return y > s  # Past stop line if y is greater
    #     elif d == Direction.SOUTH:  # moving UP, stop line above spawn
    #         return y < s  # Past stop line if y is less
    #     elif d == Direction.EAST:   # moving LEFT, stop line to the left
    #         return x < s  # Past stop line if x is less
    #     elif d == Direction.WEST:   # moving RIGHT, stop line to the right
    #         return x > s  # Past stop line if x is greater
        
    #     return False
    
    def _compute_stop_lines(self):
        half = cfg.INTERSECTION_SIZE / 2
        offset = 10
        return {
            Direction.NORTH: half + offset,
            Direction.SOUTH: -half - offset,
            Direction.EAST: half + offset,
            Direction.WEST: -half - offset,
        }

    def _has_passed_stop_line(self, v: Vehicle) -> bool:
        d = v.direction
        x, y = v.position
        s = self.stop_lines[d]
        
        if d == Direction.NORTH:
            return y > s
        elif d == Direction.SOUTH:
            return y < s
        elif d == Direction.EAST:
            return x < s
        elif d == Direction.WEST:
            return x > s
        
        return False

    def _approaching_stop_line(self, v: Vehicle) -> bool:
        d = v.direction
        x, y = v.position
        s = self.stop_lines[d]
        threshold = 30.0
        
        if d == Direction.NORTH:
            return (y < s) and (y > s - threshold)
        if d == Direction.SOUTH:
            return (y > s) and (y < s + threshold)
        if d == Direction.EAST:
            return (x > s) and (x < s + threshold)
        if d == Direction.WEST:
            return (x < s) and (x > s - threshold)
        
        return False