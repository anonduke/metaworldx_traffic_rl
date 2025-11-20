from enum import Enum
from typing import Dict, Set
from .vehicle import Direction
from config import sim_config as cfg


class LightState(Enum):
    """Traffic light states"""
    RED = 0
    YELLOW = 1
    GREEN = 2


class Phase(Enum):
    """Traffic light phases"""
    NS_GREEN = 0    # North-South green, East-West red
    NS_YELLOW = 1   # North-South yellow, East-West red
    EW_GREEN = 2    # East-West green, North-South red
    EW_YELLOW = 3   # East-West yellow, North-South red


class TrafficLight:
    """
    Represents a single traffic light controlling one direction
    """
    
    def __init__(self, direction: Direction):
        self.direction = direction
        self.state = LightState.RED
        
    def set_state(self, state: LightState):
        """Set the light state"""
        self.state = state
    
    def is_green(self) -> bool:
        return self.state == LightState.GREEN
    
    def is_red(self) -> bool:
        return self.state == LightState.RED
    
    def is_yellow(self) -> bool:
        return self.state == LightState.YELLOW
    
    def can_pass(self) -> bool:
        """Check if vehicles can pass through"""
        return self.state == LightState.GREEN


class TrafficLightController:
    """
    Controls all traffic lights at the intersection
    Implements 4-phase cycle with safe transitions
    """
    
    def __init__(self):
        # Create lights for each direction
        self.lights = {
            Direction.NORTH: TrafficLight(Direction.NORTH),
            Direction.SOUTH: TrafficLight(Direction.SOUTH),
            Direction.EAST: TrafficLight(Direction.EAST),
            Direction.WEST: TrafficLight(Direction.WEST)
        }
        
        # Current phase
        self.current_phase = Phase.NS_GREEN
        self.phase_timer = 0.0
        self.phase_duration = cfg.MIN_GREEN_TIME
        
        # Transition tracking
        self.is_transitioning = False
        self.requested_phase = None
        self.total_switches = 0
        
        # Initialize lights
        self._update_lights()
    
    def _update_lights(self):
        """Update light states based on current phase"""
        if self.current_phase == Phase.NS_GREEN:
            self.lights[Direction.NORTH].set_state(LightState.GREEN)
            self.lights[Direction.SOUTH].set_state(LightState.GREEN)
            self.lights[Direction.EAST].set_state(LightState.RED)
            self.lights[Direction.WEST].set_state(LightState.RED)
            
        elif self.current_phase == Phase.NS_YELLOW:
            self.lights[Direction.NORTH].set_state(LightState.YELLOW)
            self.lights[Direction.SOUTH].set_state(LightState.YELLOW)
            self.lights[Direction.EAST].set_state(LightState.RED)
            self.lights[Direction.WEST].set_state(LightState.RED)
            
        elif self.current_phase == Phase.EW_GREEN:
            self.lights[Direction.NORTH].set_state(LightState.RED)
            self.lights[Direction.SOUTH].set_state(LightState.RED)
            self.lights[Direction.EAST].set_state(LightState.GREEN)
            self.lights[Direction.WEST].set_state(LightState.GREEN)
            
        elif self.current_phase == Phase.EW_YELLOW:
            self.lights[Direction.NORTH].set_state(LightState.RED)
            self.lights[Direction.SOUTH].set_state(LightState.RED)
            self.lights[Direction.EAST].set_state(LightState.YELLOW)
            self.lights[Direction.WEST].set_state(LightState.YELLOW)
    
    def update(self, dt: float):
        """
        Update traffic light controller
        
        Args:
            dt: Time step in seconds
        """
        self.phase_timer += dt
        
        # Handle automatic yellow phase transitions
        if self.is_transitioning:
            if self.phase_timer >= cfg.YELLOW_TIME:
                # Yellow phase complete, switch to requested green
                if self.requested_phase == Phase.NS_GREEN:
                    self.current_phase = Phase.NS_GREEN
                elif self.requested_phase == Phase.EW_GREEN:
                    self.current_phase = Phase.EW_GREEN
                
                self.is_transitioning = False
                self.requested_phase = None
                self.phase_timer = 0.0
                self.phase_duration = cfg.MIN_GREEN_TIME
                self._update_lights()
    
    def request_phase_change(self, target_phase: Phase) -> bool:
        """
        Request a phase change (typically from RL agent)
        
        Args:
            target_phase: Desired phase (NS_GREEN or EW_GREEN)
            
        Returns:
            True if phase change initiated, False otherwise
        """
        # Can't change during transition
        if self.is_transitioning:
            return False
        
        # Can't change to same phase
        if self._is_same_phase_group(target_phase):
            return False
        
        # Check minimum green time
        if self.phase_timer < cfg.MIN_GREEN_TIME:
            return False
        
        # Initiate yellow phase transition
        if self.current_phase == Phase.NS_GREEN:
            self.current_phase = Phase.NS_YELLOW
        elif self.current_phase == Phase.EW_GREEN:
            self.current_phase = Phase.EW_YELLOW
        
        self.is_transitioning = True
        self.requested_phase = target_phase
        self.phase_timer = 0.0
        self.total_switches += 1
        self._update_lights()
        
        return True
    
    def _is_same_phase_group(self, target_phase: Phase) -> bool:
        """Check if target phase is in the same group as current"""
        current_is_ns = self.current_phase in [Phase.NS_GREEN, Phase.NS_YELLOW]
        target_is_ns = target_phase in [Phase.NS_GREEN, Phase.NS_YELLOW]
        return current_is_ns == target_is_ns
    
    def get_green_directions(self) -> Set[Direction]:
        """Get directions that currently have green light"""
        return {d for d, light in self.lights.items() if light.is_green()}
    
    def get_red_directions(self) -> Set[Direction]:
        """Get directions that currently have red light"""
        return {d for d, light in self.lights.items() if light.is_red()}
    
    def can_direction_pass(self, direction: Direction) -> bool:
        """Check if a direction can pass through intersection"""
        return self.lights[direction].can_pass()
    
    def get_state_vector(self) -> list:
        """
        Get state representation for RL agent
        
        Returns:
            List of features:
            - Current phase (one-hot: 4 values)
            - Phase timer (1 value)
            - Is transitioning (1 value)
        """
        phase_onehot = [0, 0, 0, 0]
        phase_onehot[self.current_phase.value] = 1
        
        return phase_onehot + [
            self.phase_timer / cfg.MAX_GREEN_TIME,  # Normalized
            float(self.is_transitioning)
        ]
    
    def reset(self):
        """Reset traffic light controller to initial state"""
        self.current_phase = Phase.NS_GREEN
        self.phase_timer = 0.0
        self.phase_duration = cfg.MIN_GREEN_TIME
        self.is_transitioning = False
        self.requested_phase = None
        self.total_switches = 0
        self._update_lights()
    
    def get_current_phase_name(self) -> str:
        """Get human-readable phase name"""
        names = {
            Phase.NS_GREEN: "North-South GREEN",
            Phase.NS_YELLOW: "North-South YELLOW",
            Phase.EW_GREEN: "East-West GREEN",
            Phase.EW_YELLOW: "East-West YELLOW"
        }
        return names[self.current_phase]
    
    def __repr__(self) -> str:
        return (f"TrafficLightController(phase={self.current_phase.name}, "
                f"timer={self.phase_timer:.1f}s, "
                f"transitioning={self.is_transitioning})")