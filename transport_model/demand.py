"""
Demand Modeling Module
======================

Implements travel demand modeling including trip generation,
distribution, and OD matrix management.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, field


@dataclass
class TripGenerationRates:
    """Trip generation rates by land use type."""
    residential_rate: float = 3.5  # trips/household/day
    employment_rate: float = 2.8  # trips/employee/day
    commercial_rate: float = 4.2  # trips/1000 sq ft/day
    school_rate: float = 1.5  # trips/student/day
    other_rate: float = 2.0  # trips/unit/day


@dataclass
class GravityModelParameters:
    """Parameters for gravity model trip distribution."""
    alpha: float = 1.0  # Production balancing factor
    beta: float = 0.05  # Friction coefficient (time sensitivity)
    gamma: float = 1.0  # Attraction weighting
    impedance_function: str = 'exponential'  # 'exponential', 'power', or 'combined'
    calibration_iterations: int = 10


@dataclass
class ODMatrix:
    """
    Origin-Destination Matrix representing travel demand.
    
    Attributes:
        zones: List of zone IDs
        matrix: 2D numpy array of trips from origin to destination
        time_period: Time period this matrix represents
        purpose: Trip purpose (e.g., 'home_based_work', 'non_home_based')
    """
    zones: List[int]
    matrix: np.ndarray
    time_period: str = 'daily'
    purpose: str = 'all'
    
    def __post_init__(self):
        if not isinstance(self.matrix, np.ndarray):
            self.matrix = np.array(self.matrix)
        
        n_zones = len(self.zones)
        if self.matrix.shape != (n_zones, n_zones):
            raise ValueError(f"Matrix shape {self.matrix.shape} doesn't match zones ({n_zones})")
    
    @property
    def n_zones(self) -> int:
        return len(self.zones)
    
    @property
    def total_trips(self) -> float:
        """Total number of trips in the matrix."""
        return np.sum(self.matrix)
    
    @property
    def productions(self) -> np.ndarray:
        """Trip productions by zone (row sums)."""
        return np.sum(self.matrix, axis=1)
    
    @property
    def attractions(self) -> np.ndarray:
        """Trip attractions by zone (column sums)."""
        return np.sum(self.matrix, axis=0)
    
    def get_trips(self, origin: int, destination: int) -> float:
        """Get trips between specific origin-destination pair."""
        try:
            i = self.zones.index(origin)
            j = self.zones.index(destination)
            return self.matrix[i, j]
        except ValueError:
            return 0.0
    
    def set_trips(self, origin: int, destination: int, trips: float) -> None:
        """Set trips for specific origin-destination pair."""
        try:
            i = self.zones.index(origin)
            j = self.zones.index(destination)
            self.matrix[i, j] = trips
        except ValueError:
            pass
    
    def scale(self, factor: float) -> 'ODMatrix':
        """Scale all trips by a factor."""
        self.matrix = self.matrix * factor
        return self
    
    def add(self, other: 'ODMatrix') -> 'ODMatrix':
        """Add another OD matrix to this one."""
        if self.zones != other.zones:
            raise ValueError("Zone systems must match")
        self.matrix = self.matrix + other.matrix
        return self
    
    def filter_by_threshold(self, min_trips: float = 0.0) -> 'ODMatrix':
        """Filter out OD pairs below threshold."""
        self.matrix[self.matrix < min_trips] = 0.0
        return self
    
    def to_dataframe(self) -> pd.DataFrame:
        """Convert to pandas DataFrame."""
        df = pd.DataFrame(self.matrix, index=self.zones, columns=self.zones)
        df.index.name = 'origin'
        df.columns.name = 'destination'
        return df
    
    @classmethod
    def from_dataframe(cls, df: pd.DataFrame, time_period: str = 'daily',
                      purpose: str = 'all') -> 'ODMatrix':
        """Create ODMatrix from pandas DataFrame."""
        zones = list(df.index)
        matrix = df.values
        return cls(zones=zones, matrix=matrix, time_period=time_period, purpose=purpose)
    
    @classmethod
    def zeros(cls, zones: List[int], time_period: str = 'daily',
              purpose: str = 'all') -> 'ODMatrix':
        """Create empty OD matrix."""
        n = len(zones)
        return cls(zones=zones, matrix=np.zeros((n, n)), 
                   time_period=time_period, purpose=purpose)
    
    @classmethod
    def uniform(cls, zones: List[int], trips_per_pair: float = 100.0,
                time_period: str = 'daily', purpose: str = 'all') -> 'ODMatrix':
        """Create OD matrix with uniform trips."""
        n = len(zones)
        matrix = np.full((n, n), trips_per_pair)
        np.fill_diagonal(matrix, 0)  # No internal trips
        return cls(zones=zones, matrix=matrix, time_period=time_period, purpose=purpose)
    
    def copy(self) -> 'ODMatrix':
        """Create a deep copy of the OD matrix."""
        return ODMatrix(
            zones=self.zones.copy(),
            matrix=self.matrix.copy(),
            time_period=self.time_period,
            purpose=self.purpose
        )


class DemandModel:
    """
    Travel demand modeling class.
    
    Implements the four-step demand modeling process:
    1. Trip Generation
    2. Trip Distribution
    3. Mode Choice (handled separately in modes module)
    4. Traffic Assignment (handled separately in assignment module)
    """
    
    def __init__(self, gen_rates: Optional[TripGenerationRates] = None,
                 gravity_params: Optional[GravityModelParameters] = None):
        self.gen_rates = gen_rates or TripGenerationRates()
        self.gravity_params = gravity_params or GravityModelParameters()
        
        # Zone data storage
        self.zone_data: Dict[int, Dict] = {}
        
        # Impedance matrix (travel times/costs between zones)
        self.impedance_matrix: Optional[np.ndarray] = None
        
        # Calibration factors
        self.production_factors: Optional[np.ndarray] = None
        self.attraction_factors: Optional[np.ndarray] = None
    
    def add_zone_data(self, zone_id: int, data: Dict) -> None:
        """
        Add socioeconomic data for a zone.
        
        Args:
            zone_id: Zone identifier
            data: Dictionary containing zone attributes like:
                  - population
                  - households
                  - employment
                  - area
                  - income
        """
        self.zone_data[zone_id] = data
    
    def calculate_productions(self, zone_id: int) -> float:
        """
        Calculate trip productions for a zone.
        
        Uses regression-based trip generation model.
        """
        data = self.zone_data.get(zone_id, {})
        
        # Base production from households
        households = data.get('households', 0)
        residential_prod = households * self.gen_rates.residential_rate
        
        # Additional production from other sources
        population = data.get('population', 0)
        pop_factor = population * 0.1  # Simplified
        
        return residential_prod + pop_factor
    
    def calculate_attractions(self, zone_id: int) -> float:
        """
        Calculate trip attractions for a zone.
        
        Based on employment and commercial activity.
        """
        data = self.zone_data.get(zone_id, {})
        
        # Employment-based attractions
        employment = data.get('employment', 0)
        emp_attraction = employment * self.gen_rates.employment_rate
        
        # Commercial attractions
        commercial_area = data.get('commercial_area', 0)
        comm_attraction = commercial_area * self.gen_rates.commercial_rate / 1000
        
        return emp_attraction + comm_attraction
    
    def generate_synthetic_population(self, zones: List[int]) -> Tuple[np.ndarray, np.ndarray]:
        """
        Generate trip productions and attractions for all zones.
        
        Returns:
            Tuple of (productions, attractions) arrays
        """
        productions = np.zeros(len(zones))
        attractions = np.zeros(len(zones))
        
        for i, zone_id in enumerate(zones):
            productions[i] = self.calculate_productions(zone_id)
            attractions[i] = self.calculate_attractions(zone_id)
        
        return productions, attractions
    
    def calculate_impedance(self, zones: List[int], 
                           travel_times: Dict[Tuple[int, int], float]) -> np.ndarray:
        """
        Calculate impedance matrix from travel times.
        
        Args:
            zones: List of zone IDs
            travel_times: Dictionary mapping (origin, destination) to travel time
        
        Returns:
            2D numpy array of impedances
        """
        n = len(zones)
        impedance = np.zeros((n, n))
        
        for i, origin in enumerate(zones):
            for j, destination in enumerate(zones):
                if i == j:
                    impedance[i, j] = 0.0
                else:
                    tt = travel_times.get((origin, destination), float('inf'))
                    impedance[i, j] = tt
        
        self.impedance_matrix = impedance
        return impedance
    
    def friction_factor(self, impedance: float) -> float:
        """
        Calculate friction factor based on impedance.
        
        Different functional forms available:
        - Exponential: exp(-beta * impedance)
        - Power: impedance^(-beta)
        - Combined: impedance^(-alpha) * exp(-beta * impedance)
        """
        if impedance <= 0:
            return 0.0
        
        func_type = self.gravity_params.impedance_function
        beta = self.gravity_params.beta
        
        if func_type == 'exponential':
            return np.exp(-beta * impedance)
        elif func_type == 'power':
            return np.power(impedance, -beta)
        elif func_type == 'combined':
            alpha = self.gravity_params.alpha
            return np.power(impedance, -alpha) * np.exp(-beta * impedance)
        else:
            return np.exp(-beta * impedance)
    
    def gravity_model(self, productions: np.ndarray, attractions: np.ndarray,
                     impedance: Optional[np.ndarray] = None) -> ODMatrix:
        """
        Apply gravity model for trip distribution.
        
        Args:
            productions: Array of trip productions by zone
            attractions: Array of trip attractions by zone
            impedance: Impedance matrix (optional, uses stored if None)
        
        Returns:
            ODMatrix with distributed trips
        """
        if impedance is None:
            impedance = self.impedance_matrix
        
        if impedance is None:
            raise ValueError("Impedance matrix not provided")
        
        n = len(productions)
        zones = list(range(n))
        
        # Calculate friction factors
        friction = np.vectorize(self.friction_factor)(impedance)
        
        # Initialize trip matrix
        trips = np.zeros((n, n))
        
        # Iterative proportional fitting (IPF) for balancing
        for iteration in range(self.gravity_params.calibration_iterations):
            # Calculate destination choice probabilities
            for i in range(n):
                if productions[i] > 0:
                    # Weighted attractions
                    weighted_attr = attractions * friction[i, :]
                    sum_weighted = np.sum(weighted_attr)
                    
                    if sum_weighted > 0:
                        trips[i, :] = productions[i] * weighted_attr / sum_weighted
            
            # Balance attractions
            current_attractions = np.sum(trips, axis=0)
            for j in range(n):
                if current_attractions[j] > 0:
                    adjustment = attractions[j] / current_attractions[j]
                    trips[:, j] *= min(adjustment, 10.0)  # Cap adjustment
            
            # Balance productions
            current_productions = np.sum(trips, axis=1)
            for i in range(n):
                if current_productions[i] > 0:
                    adjustment = productions[i] / current_productions[i]
                    trips[i, :] *= min(adjustment, 10.0)
        
        # Create OD matrix
        od_matrix = ODMatrix(zones=zones, matrix=trips)
        
        return od_matrix
    
    def calibrate_gravity_model(self, observed_od: ODMatrix,
                               productions: np.ndarray,
                               attractions: np.ndarray,
                               impedance: np.ndarray) -> Dict[str, float]:
        """
        Calibrate gravity model parameters to match observed data.
        
        Uses simple grid search for calibration.
        
        Returns:
            Dictionary of calibrated parameters
        """
        best_beta = self.gravity_params.beta
        best_error = float('inf')
        
        # Grid search over beta values
        for beta in np.linspace(0.01, 0.2, 20):
            self.gravity_params.beta = beta
            predicted = self.gravity_model(productions, attractions, impedance)
            
            # Calculate error (RMSE)
            error = np.sqrt(np.mean((predicted.matrix - observed_od.matrix)**2))
            
            if error < best_error:
                best_error = error
                best_beta = beta
        
        self.gravity_params.beta = best_beta
        
        return {
            'beta': best_beta,
            'rmse': best_error
        }
    
    def apply_growth_factor(self, od_matrix: ODMatrix, 
                           growth_factors: Dict[int, float]) -> ODMatrix:
        """
        Apply zone-specific growth factors to OD matrix.
        
        Args:
            od_matrix: Base year OD matrix
            growth_factors: Dictionary mapping zone_id to growth factor
        
        Returns:
            Future year OD matrix
        """
        future_matrix = od_matrix.matrix.copy()
        
        for i, origin in enumerate(od_matrix.zones):
            origin_factor = growth_factors.get(origin, 1.0)
            for j, destination in enumerate(od_matrix.zones):
                dest_factor = growth_factors.get(destination, 1.0)
                # Average of origin and destination factors
                combined_factor = np.sqrt(origin_factor * dest_factor)
                future_matrix[i, j] *= combined_factor
        
        return ODMatrix(
            zones=od_matrix.zones,
            matrix=future_matrix,
            time_period=od_matrix.time_period,
            purpose=od_matrix.purpose
        )
    
    def create_time_period_matrices(self, daily_matrix: ODMatrix,
                                   time_factors: Optional[Dict[str, np.ndarray]] = None
                                   ) -> Dict[str, ODMatrix]:
        """
        Create time-period specific OD matrices from daily matrix.
        
        Args:
            daily_matrix: Daily OD matrix
            time_factors: Factors for each time period (default: standard factors)
        
        Returns:
            Dictionary of OD matrices by time period
        """
        if time_factors is None:
            # Standard time period factors (AM, MD, PM, EV, NT)
            time_factors = {
                'AM': np.full(daily_matrix.n_zones, 0.12),  # 7-9 AM
                'MD': np.full(daily_matrix.n_zones, 0.28),  # 9 AM-4 PM
                'PM': np.full(daily_matrix.n_zones, 0.15),  # 4-7 PM
                'EV': np.full(daily_matrix.n_zones, 0.30),  # 7-10 PM
                'NT': np.full(daily_matrix.n_zones, 0.15)   # 10 PM-7 AM
            }
        
        matrices = {}
        for period, factors in time_factors.items():
            period_matrix = daily_matrix.matrix * factors.reshape(-1, 1)
            matrices[period] = ODMatrix(
                zones=daily_matrix.zones,
                matrix=period_matrix,
                time_period=period,
                purpose=daily_matrix.purpose
            )
        
        return matrices
    
    def export_to_csv(self, od_matrix: ODMatrix, filepath: str) -> None:
        """Export OD matrix to CSV file."""
        df = od_matrix.to_dataframe()
        df.to_csv(filepath)
    
    @classmethod
    def import_from_csv(cls, filepath: str, time_period: str = 'daily',
                       purpose: str = 'all') -> ODMatrix:
        """Import OD matrix from CSV file."""
        df = pd.read_csv(filepath, index_col=0)
        return ODMatrix.from_dataframe(df, time_period, purpose)
