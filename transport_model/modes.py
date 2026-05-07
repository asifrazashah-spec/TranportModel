"""
Transportation Modes Module
============================

Defines different transportation modes and their characteristics.
Supports: Car, Taxi, Bike, Walk, Bus, and Metro.
"""

import numpy as np
from typing import Dict, List, Optional, Set
from dataclasses import dataclass, field
from enum import Enum


class ModeType(Enum):
    """Enumeration of transportation mode types."""
    CAR = "car"
    TAXI = "taxi"
    BIKE = "bike"
    WALK = "walk"
    BUS = "bus"
    METRO = "metro"


@dataclass
class ModeParameters:
    """
    Parameters defining characteristics of a transportation mode.
    
    Attributes:
        free_flow_speed: Free-flow speed (km/h)
        value_of_time: Value of time ($/hour)
        operating_cost: Operating cost per km ($/km)
        capacity_factor: Capacity factor relative to standard vehicle
        emission_factor: CO2 emissions per km (g/km)
        access_time: Average access/egress time (minutes)
        waiting_time_factor: Factor for waiting time perception
        comfort_level: Comfort level (1-5 scale)
        modes_allowed: Which link types this mode can use
    """
    free_flow_speed: float = 50.0
    value_of_time: float = 15.0  # $/hour
    operating_cost: float = 0.15  # $/km
    capacity_factor: float = 1.0
    emission_factor: float = 120.0  # g CO2/km
    access_time: float = 0.0  # minutes
    waiting_time_factor: float = 1.0
    comfort_level: int = 3
    modes_allowed: Set[str] = field(default_factory=lambda: {'car'})


class Mode:
    """
    Base class for transportation modes.
    
    Provides common functionality for all transportation modes.
    """
    
    def __init__(self, mode_type: ModeType, params: Optional[ModeParameters] = None):
        self.mode_type = mode_type
        self.params = params if params else ModeParameters()
        self.name = mode_type.value
    
    def calculate_travel_time(self, distance_km: float, congestion_factor: float = 1.0) -> float:
        """
        Calculate travel time for a given distance.
        
        Args:
            distance_km: Distance in kilometers
            congestion_factor: Factor representing congestion (>1 means slower)
        
        Returns:
            Travel time in minutes
        """
        effective_speed = self.params.free_flow_speed / max(congestion_factor, 1.0)
        if effective_speed <= 0:
            return float('inf')
        return (distance_km / effective_speed) * 60
    
    def calculate_generalized_cost(self, travel_time_min: float, distance_km: float,
                                   toll: float = 0.0, parking_cost: float = 0.0) -> float:
        """
        Calculate generalized cost including time and monetary costs.
        
        Args:
            travel_time_min: Travel time in minutes
            distance_km: Distance in kilometers
            toll: Toll cost ($)
            parking_cost: Parking cost ($)
        
        Returns:
            Generalized cost in monetary units
        """
        time_cost = travel_time_min / 60 * self.params.value_of_time
        operating_cost = distance_km * self.params.operating_cost
        return time_cost + operating_cost + toll + parking_cost
    
    def calculate_emissions(self, distance_km: float) -> float:
        """
        Calculate emissions for a trip.
        
        Args:
            distance_km: Distance in kilometers
        
        Returns:
            Emissions in grams of CO2
        """
        return distance_km * self.params.emission_factor
    
    def is_mode_allowed_on_link(self, link_modes: Set[str]) -> bool:
        """Check if this mode is allowed on a link with given modes."""
        return bool(self.params.modes_allowed & link_modes)
    
    def __repr__(self):
        return f"{self.__class__.__name__}({self.name})"


class CarMode(Mode):
    """
    Private car mode.
    
    Characteristics:
    - Uses road network
    - Subject to congestion
    - Parking required at destination
    """
    
    def __init__(self):
        params = ModeParameters(
            free_flow_speed=60.0,
            value_of_time=18.0,
            operating_cost=0.20,
            capacity_factor=1.0,
            emission_factor=150.0,
            access_time=5.0,  # Walking to/from parking
            waiting_time_factor=0.5,
            comfort_level=4,
            modes_allowed={'car', 'taxi'}
        )
        super().__init__(ModeType.CAR, params)
        self.parking_cost_per_hour = 2.0
    
    def calculate_generalized_cost(self, travel_time_min: float, distance_km: float,
                                   toll: float = 0.0, parking_cost: float = 0.0) -> float:
        """Include parking cost in generalized cost."""
        base_cost = super().calculate_generalized_cost(travel_time_min, distance_km, toll)
        # Estimate parking duration based on trip purpose (simplified)
        parking_duration = max(travel_time_min / 60, 0.5)  # At least 30 min
        return base_cost + parking_duration * self.parking_cost_per_hour


class TaxiMode(Mode):
    """
    Taxi/ride-hailing mode.
    
    Characteristics:
    - Uses road network
    - No parking required
    - Higher operating cost (fare)
    - Waiting time for pickup
    """
    
    def __init__(self):
        params = ModeParameters(
            free_flow_speed=60.0,
            value_of_time=20.0,
            operating_cost=0.50,  # Higher due to fare
            capacity_factor=1.0,
            emission_factor=150.0,
            access_time=3.0,  # Wait for pickup
            waiting_time_factor=2.0,  # Waiting feels longer
            comfort_level=4,
            modes_allowed={'car', 'taxi'}
        )
        super().__init__(ModeType.TAXI, params)
        self.base_fare = 3.0
        self.wait_time_for_pickup = 5.0  # minutes
    
    def calculate_generalized_cost(self, travel_time_min: float, distance_km: float,
                                   toll: float = 0.0, parking_cost: float = 0.0) -> float:
        """Calculate taxi fare-based cost."""
        # Taxi fare: base + per km + per minute
        fare = self.base_fare + (distance_km * 1.5) + (travel_time_min * 0.3)
        time_cost = (travel_time_min + self.wait_time_for_pickup) / 60 * self.params.value_of_time
        return fare + time_cost


class BikeMode(Mode):
    """
    Bicycle mode.
    
    Characteristics:
    - Uses bike lanes and local roads
    - Not affected by congestion (to same extent)
    - Physical effort required
    - Weather dependent
    """
    
    def __init__(self):
        params = ModeParameters(
            free_flow_speed=15.0,
            value_of_time=12.0,
            operating_cost=0.02,  # Minimal
            capacity_factor=0.1,  # Takes less space
            emission_factor=0.0,  # Zero emissions
            access_time=2.0,  # Getting bike ready
            waiting_time_factor=0.5,
            comfort_level=2,
            modes_allowed={'bike', 'local'}
        )
        super().__init__(ModeType.BIKE, params)
        self.weather_factor = 1.0  # 1.0 = good weather, >1 = worse conditions
        self.elevation_factor = 1.0  # Affected by hills
    
    def calculate_travel_time(self, distance_km: float, congestion_factor: float = 1.0) -> float:
        """Bike travel time affected by weather and elevation."""
        effective_speed = self.params.free_flow_speed / (self.weather_factor * self.elevation_factor)
        if effective_speed <= 0:
            return float('inf')
        return (distance_km / effective_speed) * 60
    
    def calculate_generalized_cost(self, travel_time_min: float, distance_km: float,
                                   toll: float = 0.0, parking_cost: float = 0.0) -> float:
        """Bike cost includes effort disutility."""
        base_cost = super().calculate_generalized_cost(travel_time_min, distance_km, toll)
        # Add effort penalty for longer trips
        effort_penalty = max(0, (distance_km - 5)) * 0.5  # Penalty after 5 km
        return base_cost + effort_penalty


class WalkMode(Mode):
    """
    Walking mode.
    
    Characteristics:
    - Uses sidewalks and pedestrian paths
    - Not affected by traffic congestion
    - Limited to short distances
    - Zero emissions
    """
    
    def __init__(self):
        params = ModeParameters(
            free_flow_speed=5.0,
            value_of_time=10.0,
            operating_cost=0.0,
            capacity_factor=0.05,
            emission_factor=0.0,
            access_time=0.0,
            waiting_time_factor=0.5,
            comfort_level=2,
            modes_allowed={'walk', 'sidewalk'}
        )
        super().__init__(ModeType.WALK, params)
        self.max_reasonable_distance = 3.0  # km
        self.weather_factor = 1.0
    
    def calculate_travel_time(self, distance_km: float, congestion_factor: float = 1.0) -> float:
        """Walking time, potentially affected by weather."""
        effective_speed = self.params.free_flow_speed / self.weather_factor
        if effective_speed <= 0:
            return float('inf')
        return (distance_km / effective_speed) * 60
    
    def calculate_generalized_cost(self, travel_time_min: float, distance_km: float,
                                   toll: float = 0.0, parking_cost: float = 0.0) -> float:
        """Walking cost with distance penalty."""
        base_cost = super().calculate_generalized_cost(travel_time_min, distance_km, toll)
        # Strong penalty for long walking distances
        if distance_km > self.max_reasonable_distance:
            base_cost += (distance_km - self.max_reasonable_distance) * 10
        return base_cost


class BusMode(Mode):
    """
    Bus transit mode.
    
    Characteristics:
    - Fixed routes and schedules
    - Waiting time at stops
    - Boarding/alighting time
    - May use dedicated lanes
    """
    
    def __init__(self):
        params = ModeParameters(
            free_flow_speed=25.0,
            value_of_time=14.0,
            operating_cost=0.10,  # Fare per km
            capacity_factor=3.0,  # High capacity
            emission_factor=80.0,  # Per passenger (assuming avg occupancy)
            access_time=5.0,  # Walk to stop
            waiting_time_factor=1.5,  # Waiting feels longer
            comfort_level=3,
            modes_allowed={'bus', 'arterial', 'collector'}
        )
        super().__init__(ModeType.BUS, params)
        self.base_fare = 2.0
        self.average_wait_time = 7.5  # minutes (half of headway for 15 min frequency)
        self.boarding_time = 1.5  # minutes per boarding
        self.transfer_penalty = 5.0  # minutes equivalent penalty for transfers
    
    def calculate_generalized_cost(self, travel_time_min: float, distance_km: float,
                                   toll: float = 0.0, parking_cost: float = 0.0,
                                   num_transfers: int = 0) -> float:
        """Bus cost including wait time and transfer penalties."""
        total_time = travel_time_min + self.average_wait_time + self.boarding_time
        total_time += num_transfers * self.transfer_penalty
        
        time_cost = total_time / 60 * self.params.value_of_time
        fare = self.base_fare + distance_km * self.params.operating_cost
        
        return time_cost + fare
    
    def calculate_travel_time(self, distance_km: float, congestion_factor: float = 1.0) -> float:
        """Bus travel time with stop delays."""
        base_time = super().calculate_travel_time(distance_km, congestion_factor)
        # Add delay for stops (assume 1 stop per km)
        num_stops = max(1, int(distance_km))
        stop_delay = num_stops * 0.5  # 30 seconds per stop
        return base_time + stop_delay


class MetroMode(Mode):
    """
    Metro/subway transit mode.
    
    Characteristics:
    - Fixed guideway, no traffic interference
    - High frequency service
    - Station access required
    - High capacity
    """
    
    def __init__(self):
        params = ModeParameters(
            free_flow_speed=40.0,
            value_of_time=14.0,
            operating_cost=0.12,
            capacity_factor=5.0,  # Very high capacity
            emission_factor=40.0,  # Per passenger (electric)
            access_time=8.0,  # Walk to station + access time
            waiting_time_factor=1.2,
            comfort_level=4,
            modes_allowed={'metro', 'transfer'}
        )
        super().__init__(ModeType.METRO, params)
        self.base_fare = 2.5
        self.average_wait_time = 4.0  # minutes (higher frequency)
        self.boarding_time = 1.0
        self.transfer_penalty = 4.0
    
    def calculate_generalized_cost(self, travel_time_min: float, distance_km: float,
                                   toll: float = 0.0, parking_cost: float = 0.0,
                                   num_transfers: int = 0) -> float:
        """Metro cost including wait time and transfer penalties."""
        total_time = travel_time_min + self.average_wait_time + self.boarding_time
        total_time += num_transfers * self.transfer_penalty
        
        time_cost = total_time / 60 * self.params.value_of_time
        fare = self.base_fare + distance_km * self.params.operating_cost
        
        return time_cost + fare


class ModeChoiceModel:
    """
    Discrete choice model for mode selection.
    
    Implements a multinomial logit model for mode choice based on
    generalized costs of available modes.
    """
    
    def __init__(self):
        self.modes: Dict[str, Mode] = {}
        self.alternative_specific_constants: Dict[str, float] = {
            'car': 0.0,
            'taxi': -1.0,
            'bike': 1.5,
            'walk': 2.0,
            'bus': 0.5,
            'metro': 0.3
        }
        self.cost_coefficient = -0.1  # Sensitivity to cost
    
    def add_mode(self, mode: Mode) -> None:
        """Add a mode to the choice set."""
        self.modes[mode.name] = mode
    
    def calculate_utilities(self, travel_times: Dict[str, float], 
                           distances: Dict[str, float],
                           attributes: Optional[Dict] = None) -> Dict[str, float]:
        """
        Calculate utility for each mode.
        
        Args:
            travel_times: Dictionary of travel times by mode (minutes)
            distances: Dictionary of distances by mode (km)
            attributes: Additional attributes (tolls, parking, etc.)
        
        Returns:
            Dictionary of utilities by mode
        """
        if attributes is None:
            attributes = {}
        
        utilities = {}
        for mode_name, mode in self.modes.items():
            tt = travel_times.get(mode_name, float('inf'))
            dist = distances.get(mode_name, float('inf'))
            
            if tt == float('inf') or dist == float('inf'):
                utilities[mode_name] = float('-inf')
                continue
            
            # Calculate generalized cost
            toll = attributes.get('toll', {}).get(mode_name, 0.0)
            parking = attributes.get('parking', {}).get(mode_name, 0.0)
            transfers = attributes.get('transfers', {}).get(mode_name, 0)
            
            if isinstance(mode, (BusMode, MetroMode)):
                gc = mode.calculate_generalized_cost(tt, dist, toll, parking, transfers)
            else:
                gc = mode.calculate_generalized_cost(tt, dist, toll, parking)
            
            # Utility = ASC + beta * generalized_cost
            asc = self.alternative_specific_constants.get(mode_name, 0.0)
            utilities[mode_name] = asc + self.cost_coefficient * gc
        
        return utilities
    
    def calculate_probabilities(self, utilities: Dict[str, float]) -> Dict[str, float]:
        """
        Calculate choice probabilities using multinomial logit.
        
        Args:
            utilities: Dictionary of utilities by mode
        
        Returns:
            Dictionary of choice probabilities by mode
        """
        # Handle case where all utilities are -inf
        if all(u == float('-inf') for u in utilities.values()):
            n_modes = len(utilities)
            return {m: 1.0/n_modes for m in utilities}
        
        # Calculate exponentials (with numerical stability)
        max_util = max(u for u in utilities.values() if u != float('-inf'))
        exp_utils = {}
        for mode, util in utilities.items():
            if util == float('-inf'):
                exp_utils[mode] = 0.0
            else:
                exp_utils[mode] = np.exp(util - max_util)
        
        # Calculate probabilities
        sum_exp = sum(exp_utils.values())
        if sum_exp == 0:
            n_modes = len(utilities)
            return {m: 1.0/n_modes for m in utilities}
        
        probabilities = {mode: exp_u / sum_exp for mode, exp_u in exp_utils.items()}
        return probabilities
    
    def choose_mode(self, travel_times: Dict[str, float],
                   distances: Dict[str, float],
                   attributes: Optional[Dict] = None,
                   random_seed: Optional[int] = None) -> str:
        """
        Simulate mode choice for a trip.
        
        Args:
            travel_times: Travel times by mode
            distances: Distances by mode
            attributes: Additional attributes
            random_seed: Random seed for reproducibility
        
        Returns:
            Chosen mode name
        """
        utilities = self.calculate_utilities(travel_times, distances, attributes)
        probabilities = self.calculate_probabilities(utilities)
        
        # Sample from the distribution
        modes = list(probabilities.keys())
        probs = [probabilities[m] for m in modes]
        
        if random_seed is not None:
            np.random.seed(random_seed)
        
        chosen_idx = np.random.choice(len(modes), p=probs)
        return modes[chosen_idx]
    
    def predict_mode_shares(self, travel_times: Dict[str, float],
                           distances: Dict[str, float],
                           attributes: Optional[Dict] = None) -> Dict[str, float]:
        """
        Predict aggregate mode shares.
        
        Args:
            travel_times: Travel times by mode
            distances: Distances by mode
            attributes: Additional attributes
        
        Returns:
            Dictionary of predicted mode shares
        """
        utilities = self.calculate_utilities(travel_times, distances, attributes)
        return self.calculate_probabilities(utilities)
