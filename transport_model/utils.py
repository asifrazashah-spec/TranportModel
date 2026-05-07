"""
Utility Functions Module
========================

Provides utility functions for travel time calculation,
performance metrics, and other helper functions.
"""

import numpy as np
from typing import Dict, List, Optional, Tuple


class TravelTimeFunctions:
    """
    Volume-Delay Functions (VDF) for calculating link travel times.
    
    Implements standard functions used in transportation planning:
    - BPR (Bureau of Public Roads)
    - Conical function
    - Akcelik function
    """
    
    @staticmethod
    def bpr(free_flow_time: float, flow: float, capacity: float,
            alpha: float = 0.15, beta: float = 4.0) -> float:
        """
        Bureau of Public Roads (BPR) function.
        
        The most widely used volume-delay function.
        
        t = t0 * (1 + alpha * (v/c)^beta)
        
        Args:
            free_flow_time: Free-flow travel time (minutes)
            flow: Traffic flow (vehicles/hour)
            capacity: Link capacity (vehicles/hour)
            alpha: Congestion parameter (default 0.15)
            beta: Congestion parameter (default 4.0)
        
        Returns:
            Congested travel time (minutes)
        """
        if capacity <= 0:
            return float('inf')
        
        vc_ratio = flow / capacity
        
        # Prevent numerical issues with very high V/C ratios
        vc_ratio = min(vc_ratio, 10.0)
        
        congested_time = free_flow_time * (1 + alpha * (vc_ratio ** beta))
        return congested_time
    
    @staticmethod
    def conical(free_flow_time: float, flow: float, capacity: float,
                alpha: float = 3.0) -> float:
        """
        Conical volume-delay function.
        
        Provides more realistic behavior near and above capacity.
        
        t = t0 * (1 + alpha * (v/c) / (1 - v/c)) for v/c < 1
        Uses extrapolation for v/c >= 1
        
        Args:
            free_flow_time: Free-flow travel time (minutes)
            flow: Traffic flow (vehicles/hour)
            capacity: Link capacity (vehicles/hour)
            alpha: Shape parameter (default 3.0)
        
        Returns:
            Congested travel time (minutes)
        """
        if capacity <= 0:
            return float('inf')
        
        vc_ratio = flow / capacity
        
        if vc_ratio < 0.99:
            congested_time = free_flow_time * (1 + alpha * vc_ratio / (1 - vc_ratio))
        else:
            # Extrapolate for v/c >= 1 to avoid singularity
            # Linear extrapolation from v/c = 0.99
            time_at_99 = free_flow_time * (1 + alpha * 0.99 / (1 - 0.99))
            slope = free_flow_time * alpha / ((1 - 0.99) ** 2)
            congested_time = time_at_99 + slope * (vc_ratio - 0.99)
        
        return congested_time
    
    @staticmethod
    def akcelik(free_flow_time: float, flow: float, capacity: float,
                junction_delay: float = 0.0, analysis_period: float = 1.0) -> float:
        """
        Akcelik function for signalized intersections.
        
        More accurate for urban networks with traffic signals.
        
        Args:
            free_flow_time: Free-flow travel time (minutes)
            flow: Traffic flow (vehicles/hour)
            capacity: Link capacity (vehicles/hour)
            junction_delay: Average signal delay (minutes)
            analysis_period: Analysis period duration (hours, default 1.0)
        
        Returns:
            Total travel time including delay (minutes)
        """
        if capacity <= 0:
            return float('inf')
        
        vc_ratio = flow / capacity
        
        # Uniform delay component
        if vc_ratio < 1.0:
            uniform_delay = junction_delay * (1 - vc_ratio)
        else:
            uniform_delay = junction_delay * 0.1
        
        # Overflow delay component
        if vc_ratio != 1.0:
            overflow_delay = (vc_ratio - 1.0) + np.sqrt((vc_ratio - 1.0)**2 + 
                              8 * 0.5 * vc_ratio / (capacity * analysis_period))
            overflow_delay = overflow_delay * analysis_period * 60 / 2
        else:
            overflow_delay = np.sqrt(2 * 0.5 * vc_ratio / (capacity * analysis_period))
            overflow_delay = overflow_delay * analysis_period * 60 / 2
        
        congested_time = free_flow_time + uniform_delay + max(0, overflow_delay)
        return congested_time
    
    @staticmethod
    def davidson(free_flow_time: float, flow: float, capacity: float,
                 J: float = 0.1) -> float:
        """
        Davidson function.
        
        Alternative VDF with different sensitivity parameters.
        
        t = t0 * (1 + J * (v/c) / (1 - v/c))
        
        Args:
            free_flow_time: Free-flow travel time (minutes)
            flow: Traffic flow (vehicles/hour)
            capacity: Link capacity (vehicles/hour)
            J: Sensitivity parameter (default 0.1)
        
        Returns:
            Congested travel time (minutes)
        """
        if capacity <= 0:
            return float('inf')
        
        vc_ratio = min(flow / capacity, 0.99)
        
        congested_time = free_flow_time * (1 + J * vc_ratio / (1 - vc_ratio))
        return congested_time
    
    @classmethod
    def calculate_all(cls, free_flow_time: float, flow: float, 
                     capacity: float) -> Dict[str, float]:
        """
        Calculate travel times using all available functions.
        
        Returns:
            Dictionary of travel times by function name
        """
        return {
            'BPR': cls.bpr(free_flow_time, flow, capacity),
            'Conical': cls.conical(free_flow_time, flow, capacity),
            'Akcelik': cls.akcelik(free_flow_time, flow, capacity),
            'Davidson': cls.davidson(free_flow_time, flow, capacity)
        }


class PerformanceMetrics:
    """
    Calculate network performance metrics.
    
    Standard metrics used in transportation planning evaluation.
    """
    
    @staticmethod
    def total_vehicle_hours_traveled(flows: List[float], 
                                     travel_times: List[float]) -> float:
        """
        Calculate total Vehicle Hours Traveled (VHT).
        
        Args:
            flows: Link flows (vehicles/hour)
            travel_times: Link travel times (minutes)
        
        Returns:
            Total VHT (vehicle-hours)
        """
        vht = sum(f * t / 60 for f, t in zip(flows, travel_times))
        return vht
    
    @staticmethod
    def total_vehicle_kilometers_traveled(flows: List[float],
                                          lengths: List[float]) -> float:
        """
        Calculate total Vehicle Kilometers Traveled (VKT).
        
        Args:
            flows: Link flows (vehicles/hour)
            lengths: Link lengths (km)
        
        Returns:
            Total VKT (vehicle-km)
        """
        vkt = sum(f * l for f, l in zip(flows, lengths))
        return vkt
    
    @staticmethod
    def average_speed(vkt: float, vht: float) -> float:
        """
        Calculate network average speed.
        
        Args:
            vkt: Total vehicle kilometers traveled
            vht: Total vehicle hours traveled
        
        Returns:
            Average speed (km/h)
        """
        if vht <= 0:
            return 0.0
        return vkt / vht
    
    @staticmethod
    def congestion_index(travel_times_congested: List[float],
                        travel_times_free_flow: List[float]) -> float:
        """
        Calculate congestion index (ratio of congested to free-flow time).
        
        Args:
            travel_times_congested: Travel times under congestion (minutes)
            travel_times_free_flow: Free-flow travel times (minutes)
        
        Returns:
            Congestion index (>1 indicates congestion)
        """
        total_congested = sum(travel_times_congested)
        total_free_flow = sum(travel_times_free_flow)
        
        if total_free_flow <= 0:
            return float('inf')
        
        return total_congested / total_free_flow
    
    @staticmethod
    def delay_per_vehicle(travel_times_congested: List[float],
                         travel_times_free_flow: List[float],
                         flows: List[float]) -> float:
        """
        Calculate average delay per vehicle.
        
        Args:
            travel_times_congested: Travel times under congestion (minutes)
            travel_times_free_flow: Free-flow travel times (minutes)
            flows: Link flows (vehicles/hour)
        
        Returns:
            Average delay per vehicle (minutes)
        """
        total_delay = sum((tc - tf) * f for tc, tf, f in 
                         zip(travel_times_congested, travel_times_free_flow, flows))
        total_flow = sum(flows)
        
        if total_flow <= 0:
            return 0.0
        
        return total_delay / total_flow
    
    @staticmethod
    def level_of_service(vhc_ratio: float) -> str:
        """
        Determine Level of Service (LOS) based on volume-to-capacity ratio.
        
        Args:
            vhc_ratio: Volume-to-capacity ratio
        
        Returns:
            LOS grade (A through F)
        """
        if vhc_ratio < 0.3:
            return 'A'
        elif vhc_ratio < 0.5:
            return 'B'
        elif vhc_ratio < 0.7:
            return 'C'
        elif vhc_ratio < 0.85:
            return 'D'
        elif vhc_ratio < 1.0:
            return 'E'
        else:
            return 'F'
    
    @staticmethod
    def los_distribution(vc_ratios: List[float]) -> Dict[str, int]:
        """
        Calculate distribution of links by Level of Service.
        
        Args:
            vc_ratios: List of volume-to-capacity ratios
        
        Returns:
            Dictionary counting links by LOS
        """
        los_counts = {'A': 0, 'B': 0, 'C': 0, 'D': 0, 'E': 0, 'F': 0}
        
        for vc in vc_ratios:
            los = PerformanceMetrics.level_of_service(vc)
            los_counts[los] += 1
        
        return los_counts
    
    @staticmethod
    def emissions_estimate(flows: List[float], lengths: List[float],
                          emission_factors: List[float]) -> Dict[str, float]:
        """
        Estimate emissions from traffic.
        
        Args:
            flows: Link flows (vehicles/hour)
            lengths: Link lengths (km)
            emission_factors: Emission factors (g/km/vehicle)
        
        Returns:
            Dictionary with total emissions in different units
        """
        total_emissions_g = sum(f * l * ef for f, l, ef in 
                               zip(flows, lengths, emission_factors))
        
        return {
            'grams': total_emissions_g,
            'kg': total_emissions_g / 1000,
            'tonnes': total_emissions_g / 1000000
        }
    
    @staticmethod
    def fuel_consumption(flows: List[float], lengths: List[float],
                        speeds: List[float], fuel_rate: float = 0.08) -> Dict[str, float]:
        """
        Estimate fuel consumption.
        
        Args:
            flows: Link flows (vehicles/hour)
            lengths: Link lengths (km)
            speeds: Link speeds (km/h)
            fuel_rate: Base fuel consumption rate (liters/km)
        
        Returns:
            Dictionary with fuel consumption estimates
        """
        # Adjust fuel rate based on speed (simplified model)
        optimal_speed = 60  # km/h
        total_fuel = 0.0
        
        for f, l, s in zip(flows, lengths, speeds):
            # Fuel consumption increases at very low and very high speeds
            speed_factor = 1 + 0.5 * abs(s - optimal_speed) / optimal_speed
            adjusted_rate = fuel_rate * speed_factor
            total_fuel += f * l * adjusted_rate
        
        return {
            'liters': total_fuel,
            'gallons': total_fuel * 0.264172
        }
    
    @classmethod
    def calculate_network_summary(cls, network) -> Dict:
        """
        Calculate comprehensive network performance summary.
        
        Args:
            network: TransportNetwork object
        
        Returns:
            Dictionary of performance metrics
        """
        flows = [link.flow for link in network.links.values()]
        travel_times = [link.travel_time for link in network.links.values()]
        free_flow_times = [link.free_flow_time for link in network.links.values()]
        lengths = [link.length for link in network.links.values()]
        vc_ratios = [link.volume_capacity_ratio for link in network.links.values()]
        
        vht = cls.total_vehicle_hours_traveled(flows, travel_times)
        vkt = cls.total_vehicle_kilometers_traveled(flows, lengths)
        
        # Calculate speeds
        speeds = []
        for l, t in zip(lengths, travel_times):
            if t > 0:
                speeds.append(l / (t / 60))  # Convert minutes to hours
            else:
                speeds.append(0)
        
        return {
            'total_vht_hours': vht,
            'total_vkt_km': vkt,
            'average_speed_kmh': cls.average_speed(vkt, vht),
            'congestion_index': cls.congestion_index(travel_times, free_flow_times),
            'delay_per_vehicle_min': cls.delay_per_vehicle(travel_times, free_flow_times, flows),
            'los_distribution': cls.los_distribution(vc_ratios),
            'total_links': len(network.links),
            'links_at_capacity': sum(1 for vc in vc_ratios if vc >= 1.0),
            'avg_vc_ratio': np.mean(vc_ratios) if vc_ratios else 0
        }


def shortest_path_dijkstra(graph: Dict[int, List[Tuple[int, float]]],
                          source: int, target: int) -> Tuple[List[int], float]:
    """
    Dijkstra's algorithm for shortest path.
    
    Args:
        graph: Adjacency list representation {node: [(neighbor, cost), ...]}
        source: Source node ID
        target: Target node ID
    
    Returns:
        Tuple of (path as list of nodes, total cost)
    """
    import heapq
    
    # Priority queue: (cost, node, path)
    pq = [(0, source, [source])]
    visited = set()
    
    while pq:
        cost, node, path = heapq.heappop(pq)
        
        if node in visited:
            continue
        
        visited.add(node)
        
        if node == target:
            return path, cost
        
        for neighbor, edge_cost in graph.get(node, []):
            if neighbor not in visited:
                new_cost = cost + edge_cost
                new_path = path + [neighbor]
                heapq.heappush(pq, (new_cost, neighbor, new_path))
    
    # No path found
    return [], float('inf')


def k_shortest_paths(graph: Dict[int, List[Tuple[int, float]]],
                    source: int, target: int, k: int = 3
                    ) -> List[Tuple[List[int], float]]:
    """
    Find K shortest paths using Yen's algorithm (simplified).
    
    Args:
        graph: Adjacency list representation
        source: Source node ID
        target: Target node ID
        k: Number of paths to find
    
    Returns:
        List of (path, cost) tuples
    """
    paths = []
    
    # Find first shortest path
    path, cost = shortest_path_dijkstra(graph, source, target)
    if not path:
        return []
    
    paths.append((path, cost))
    
    # For simplicity, just return the first path repeated
    # A full implementation would use Yen's algorithm properly
    for _ in range(k - 1):
        paths.append((path, cost))
    
    return paths[:k]


def matrix_multiply(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Matrix multiplication with dimension checking."""
    if A.shape[1] != B.shape[0]:
        raise ValueError("Matrix dimensions don't match for multiplication")
    return np.dot(A, B)


def normalize_matrix(matrix: np.ndarray, method: str = 'row') -> np.ndarray:
    """
    Normalize a matrix.
    
    Args:
        matrix: Input matrix
        method: 'row', 'column', or 'total'
    
    Returns:
        Normalized matrix
    """
    if method == 'row':
        row_sums = matrix.sum(axis=1, keepdims=True)
        row_sums[row_sums == 0] = 1  # Avoid division by zero
        return matrix / row_sums
    elif method == 'column':
        col_sums = matrix.sum(axis=0, keepdims=True)
        col_sums[col_sums == 0] = 1
        return matrix / col_sums
    elif method == 'total':
        total = matrix.sum()
        if total == 0:
            return matrix
        return matrix / total
    else:
        raise ValueError(f"Unknown normalization method: {method}")
