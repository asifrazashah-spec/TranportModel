"""
Transport Simulator Module
==========================

Main simulator class that integrates all components for comprehensive
transportation planning and modeling.
"""

import numpy as np
from typing import Dict, List, Optional, Tuple
import json
from datetime import datetime

from .network import TransportNetwork, Node, Link, Zone, TransitRoute, LinkType, NodeType
from .modes import (
    Mode, CarMode, TaxiMode, BikeMode, WalkMode, BusMode, MetroMode,
    ModeChoiceModel
)
from .demand import DemandModel, ODMatrix, TripGenerationRates, GravityModelParameters
from .assignment import TrafficAssignment, TransitAssignment
from .utils import PerformanceMetrics


class TransportSimulator:
    """
    Main transportation simulation class.
    
    Integrates network, demand, modes, and assignment into a unified
    simulation framework for multi-modal transportation planning.
    
    Usage Example:
        ```python
        sim = TransportSimulator()
        sim.create_sample_network()
        sim.generate_demand()
        results = sim.run_simulation()
        sim.report_results()
        ```
    """
    
    def __init__(self, name: str = "Transport Simulation"):
        self.name = name
        self.network: Optional[TransportNetwork] = None
        self.demand_model: Optional[DemandModel] = None
        self.mode_choice_model: Optional[ModeChoiceModel] = None
        self.od_matrices: Dict[str, ODMatrix] = {}
        self.assignment_results: Dict[str, Dict] = {}
        self.transit_results: Dict[str, Dict] = {}
        
        # Simulation configuration
        self.config = {
            'vdf_type': 'BPR',
            'assignment_method': 'user_equilibrium',
            'convergence_threshold': 1e-4,
            'max_iterations': 100,
            'time_period': 'AM'
        }
        
        # Results storage
        self.simulation_history: List[Dict] = []
        self.start_time: Optional[datetime] = None
        self.end_time: Optional[datetime] = None
    
    def initialize_network(self, name: str = "Network") -> TransportNetwork:
        """
        Initialize a new transport network.
        
        Args:
            name: Network name
        
        Returns:
            Created network object
        """
        self.network = TransportNetwork(name=name)
        return self.network
    
    def add_node(self, node_id: int, x: float = 0, y: float = 0,
                node_type: NodeType = NodeType.INTERSECTION,
                zone_id: Optional[int] = None, **attributes) -> Node:
        """
        Add a node to the network.
        
        Args:
            node_id: Unique node identifier
            x, y: Coordinates
            node_type: Type of node
            zone_id: Associated zone ID
            **attributes: Additional attributes
        
        Returns:
            Created node
        """
        if self.network is None:
            raise ValueError("Network not initialized. Call initialize_network() first.")
        
        node = Node(
            node_id=node_id,
            x=x,
            y=y,
            node_type=node_type,
            zone_id=zone_id,
            attributes=attributes
        )
        self.network.add_node(node)
        return node
    
    def add_link(self, link_id: int, from_node: int, to_node: int,
                length: float = 1.0, free_flow_speed: float = 50.0,
                capacity: float = 1800.0, num_lanes: float = 1.0,
                link_type: LinkType = LinkType.LOCAL,
                modes_allowed: Optional[set] = None, **attributes) -> Link:
        """
        Add a link to the network.
        
        Args:
            link_id: Unique link identifier
            from_node: Starting node ID
            to_node: Ending node ID
            length: Length in km
            free_flow_speed: Free-flow speed in km/h
            capacity: Capacity per lane in veh/h
            num_lanes: Number of lanes
            link_type: Type of link
            modes_allowed: Set of allowed modes
            **attributes: Additional attributes
        
        Returns:
            Created link
        """
        if self.network is None:
            raise ValueError("Network not initialized.")
        
        if modes_allowed is None:
            modes_allowed = {'car'}
        
        link = Link(
            link_id=link_id,
            from_node=from_node,
            to_node=to_node,
            length=length,
            free_flow_speed=free_flow_speed,
            capacity=capacity,
            num_lanes=num_lanes,
            link_type=link_type,
            modes_allowed=modes_allowed,
            attributes=attributes
        )
        self.network.add_link(link)
        return link
    
    def add_zone(self, zone_id: int, name: str = "", centroid_node_id: Optional[int] = None,
                population: int = 0, employment: int = 0, **attributes) -> Zone:
        """
        Add a traffic analysis zone.
        
        Args:
            zone_id: Unique zone identifier
            name: Zone name
            centroid_node_id: ID of centroid connector node
            population: Zone population
            employment: Zone employment
            **attributes: Additional attributes
        
        Returns:
            Created zone
        """
        if self.network is None:
            raise ValueError("Network not initialized.")
        
        zone = Zone(
            zone_id=zone_id,
            name=name,
            centroid_node_id=centroid_node_id,
            population=population,
            employment=employment,
            attributes=attributes
        )
        self.network.add_zone(zone)
        
        # Also add to demand model if it exists
        if self.demand_model:
            self.demand_model.add_zone_data(zone_id, {
                'population': population,
                'employment': employment,
                **attributes
            })
        
        return zone
    
    def add_transit_route(self, route_id: int, route_name: str, mode: str,
                         node_sequence: List[int], frequency: float = 4.0,
                         capacity_per_vehicle: float = 80.0,
                         travel_times: Optional[List[float]] = None) -> TransitRoute:
        """
        Add a transit route.
        
        Args:
            route_id: Unique route identifier
            route_name: Route name/number
            mode: 'bus' or 'metro'
            node_sequence: Ordered list of stops
            frequency: Vehicles per hour
            capacity_per_vehicle: Passengers per vehicle
            travel_times: Travel times between stops
        
        Returns:
            Created route
        """
        if self.network is None:
            raise ValueError("Network not initialized.")
        
        route = TransitRoute(
            route_id=route_id,
            route_name=route_name,
            mode=mode,
            node_sequence=node_sequence,
            frequency=frequency,
            capacity_per_vehicle=capacity_per_vehicle,
            travel_times=travel_times or []
        )
        self.network.add_transit_route(route)
        return route
    
    def setup_modes(self, modes: Optional[List[str]] = None) -> ModeChoiceModel:
        """
        Setup transportation modes for the simulation.
        
        Args:
            modes: List of mode names to include
        
        Returns:
            Configured mode choice model
        """
        self.mode_choice_model = ModeChoiceModel()
        
        if modes is None:
            modes = ['car', 'taxi', 'bike', 'walk', 'bus', 'metro']
        
        mode_map = {
            'car': CarMode(),
            'taxi': TaxiMode(),
            'bike': BikeMode(),
            'walk': WalkMode(),
            'bus': BusMode(),
            'metro': MetroMode()
        }
        
        for mode_name in modes:
            if mode_name in mode_map:
                self.mode_choice_model.add_mode(mode_map[mode_name])
        
        return self.mode_choice_model
    
    def setup_demand(self, gen_rates: Optional[TripGenerationRates] = None,
                    gravity_params: Optional[GravityModelParameters] = None) -> DemandModel:
        """
        Setup demand model.
        
        Args:
            gen_rates: Trip generation rates
            gravity_params: Gravity model parameters
        
        Returns:
            Configured demand model
        """
        self.demand_model = DemandModel(gen_rates=gen_rates, gravity_params=gravity_params)
        
        # Add zone data from network
        if self.network:
            for zone_id, zone in self.network.zones.items():
                self.demand_model.add_zone_data(zone_id, {
                    'population': zone.population,
                    'employment': zone.employment,
                    **zone.attributes
                })
        
        return self.demand_model
    
    def generate_od_matrix(self, zones: Optional[List[int]] = None,
                          matrix_type: str = 'synthetic',
                          time_period: str = 'daily') -> ODMatrix:
        """
        Generate an OD matrix.
        
        Args:
            zones: List of zone IDs (uses all zones if None)
            matrix_type: 'synthetic' (from model) or 'uniform'
            time_period: Time period name
        
        Returns:
            Generated OD matrix
        """
        if self.network is None:
            raise ValueError("Network not initialized.")
        
        if zones is None:
            zones = list(self.network.zones.keys())
        
        if not zones:
            raise ValueError("No zones available.")
        
        if matrix_type == 'synthetic' and self.demand_model:
            # Calculate impedance from network
            travel_times = {}
            for origin in zones:
                for dest in zones:
                    if origin != dest:
                        # Use free-flow times as initial impedance
                        travel_times[(origin, dest)] = 30.0  # Default estimate
            
            impedance = self.demand_model.calculate_impedance(zones, travel_times)
            
            # Generate productions and attractions
            productions, attractions = self.demand_model.generate_synthetic_population(zones)
            
            # Apply gravity model
            od_matrix = self.demand_model.gravity_model(productions, attractions, impedance)
            od_matrix.time_period = time_period
            
        else:
            # Create uniform matrix
            od_matrix = ODMatrix.uniform(zones, trips_per_pair=100.0, time_period=time_period)
        
        self.od_matrices[time_period] = od_matrix
        return od_matrix
    
    def set_od_matrix(self, od_matrix: ODMatrix, time_period: str = 'default') -> None:
        """Set a pre-defined OD matrix."""
        self.od_matrices[time_period] = od_matrix
    
    def run_assignment(self, od_matrix: Optional[ODMatrix] = None,
                      mode: str = 'car', method: str = 'user_equilibrium',
                      verbose: bool = True) -> Dict[str, float]:
        """
        Run traffic assignment.
        
        Args:
            od_matrix: OD matrix to assign (uses default if None)
            mode: Transportation mode
            method: Assignment method ('all_or_nothing', 'user_equilibrium', 
                   'system_optimal', 'stochastic_ue')
            verbose: Print progress
        
        Returns:
            Dictionary of link flows
        """
        if self.network is None:
            raise ValueError("Network not initialized.")
        
        if od_matrix is None:
            if not self.od_matrices:
                raise ValueError("No OD matrix available. Generate or set one first.")
            od_matrix = list(self.od_matrices.values())[0]
        
        # Create assignment object
        assignment = TrafficAssignment(self.network, vdf_type=self.config['vdf_type'])
        
        # Run selected method
        if method == 'all_or_nothing':
            flows = assignment.all_or_nothing(od_matrix, mode)
        elif method == 'user_equilibrium':
            flows = assignment.user_equilibrium(od_matrix, mode, verbose)
        elif method == 'system_optimal':
            flows = assignment.system_optimal(od_matrix, mode, verbose)
        elif method == 'stochastic_ue':
            flows = assignment.stochastic_ue(od_matrix, mode)
        else:
            raise ValueError(f"Unknown assignment method: {method}")
        
        # Store results
        self.assignment_results[method] = {
            'link_flows': flows,
            'link_times': assignment.link_times,
            'summary': assignment.get_results_summary()
        }
        
        return flows
    
    def run_transit_assignment(self, od_matrix: Optional[ODMatrix] = None,
                              mode: str = 'bus') -> Dict[str, float]:
        """
        Run transit assignment.
        
        Args:
            od_matrix: Transit OD matrix
            mode: Transit mode ('bus' or 'metro')
        
        Returns:
            Dictionary of route loads
        """
        if self.network is None:
            raise ValueError("Network not initialized.")
        
        if od_matrix is None:
            if not self.od_matrices:
                raise ValueError("No OD matrix available.")
            od_matrix = list(self.od_matrices.values())[0]
        
        transit_assignment = TransitAssignment(self.network)
        route_loads = transit_assignment.assign_transit_demand(od_matrix, mode)
        
        # Calculate metrics
        metrics = transit_assignment.calculate_transit_metrics(route_loads)
        
        self.transit_results[mode] = {
            'route_loads': route_loads,
            'metrics': metrics
        }
        
        return route_loads
    
    def run_simulation(self, scenarios: Optional[List[Dict]] = None) -> Dict:
        """
        Run complete simulation workflow.
        
        Args:
            scenarios: Optional list of scenario configurations
        
        Returns:
            Comprehensive results dictionary
        """
        self.start_time = datetime.now()
        
        if scenarios is None:
            scenarios = [{'name': 'base_case'}]
        
        all_results = {}
        
        for scenario in scenarios:
            scenario_name = scenario.get('name', 'unnamed')
            print(f"\nRunning scenario: {scenario_name}")
            
            # Reset network if needed
            if scenario.get('reset', True):
                self.network.reset_flows()
            
            # Apply scenario modifications
            self._apply_scenario(scenario)
            
            # Run assignments for each mode
            scenario_results = {}
            
            # Auto assignment
            if 'auto' in scenario.get('modes', ['auto']):
                print("  Running auto assignment...")
                auto_flows = self.run_assignment(
                    method=self.config['assignment_method'],
                    verbose=False
                )
                scenario_results['auto'] = self.assignment_results.get(
                    self.config['assignment_method'], {}
                )
            
            # Transit assignment
            if 'transit' in scenario.get('modes', ['transit']):
                if self.network.transit_routes:
                    print("  Running transit assignment...")
                    for mode in ['bus', 'metro']:
                        if any(r.mode == mode for r in self.network.transit_routes.values()):
                            self.run_transit_assignment(mode=mode)
                            scenario_results[f'transit_{mode}'] = self.transit_results.get(mode, {})
            
            all_results[scenario_name] = scenario_results
        
        self.end_time = datetime.now()
        
        # Store history
        self.simulation_history.append({
            'timestamp': self.start_time.isoformat(),
            'scenarios': list(all_results.keys()),
            'duration_seconds': (self.end_time - self.start_time).total_seconds()
        })
        
        return all_results
    
    def _apply_scenario(self, scenario: Dict) -> None:
        """Apply scenario-specific modifications."""
        # Modify demand
        if 'demand_factor' in scenario:
            factor = scenario['demand_factor']
            for od_key in self.od_matrices:
                self.od_matrices[od_key].scale(factor)
        
        # Modify network capacities
        if 'capacity_changes' in scenario:
            for link_id, change in scenario['capacity_changes'].items():
                link = self.network.get_link(link_id)
                if link:
                    link.capacity *= change
        
        # Add/remove links
        if 'link_removals' in scenario:
            for link_id in scenario['link_removals']:
                self.network.remove_link(link_id)
    
    def get_performance_summary(self) -> Dict:
        """Get comprehensive performance summary."""
        if self.network is None:
            return {}
        
        summary = PerformanceMetrics.calculate_network_summary(self.network)
        
        # Add transit metrics if available
        if self.transit_results:
            transit_summary = {}
            for mode, results in self.transit_results.items():
                transit_summary[mode] = results.get('metrics', {})
            summary['transit'] = transit_summary
        
        # Add mode split if mode choice was run
        if self.mode_choice_model:
            summary['available_modes'] = list(self.mode_choice_model.modes.keys())
        
        return summary
    
    def report_results(self, format: str = 'text') -> str:
        """
        Generate results report.
        
        Args:
            format: Output format ('text', 'json', 'markdown')
        
        Returns:
            Formatted report string
        """
        summary = self.get_performance_summary()
        
        if format == 'json':
            return json.dumps(summary, indent=2, default=str)
        
        elif format == 'markdown':
            report = f"# Transportation Simulation Report\n\n"
            report += f"**Simulation:** {self.name}\n"
            report += f"**Date:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n"
            
            report += "## Network Summary\n\n"
            report += f"- Total Nodes: {len(self.network.nodes)}\n" if self.network else ""
            report += f"- Total Links: {len(self.network.links)}\n" if self.network else ""
            report += f"- Total Zones: {len(self.network.zones)}\n" if self.network else ""
            report += f"- Total Routes: {len(self.network.transit_routes)}\n\n" if self.network else ""
            
            report += "## Performance Metrics\n\n"
            report += f"- Average Speed: {summary.get('average_speed_kmh', 0):.1f} km/h\n"
            report += f"- Congestion Index: {summary.get('congestion_index', 0):.2f}\n"
            report += f"- Delay per Vehicle: {summary.get('delay_per_vehicle_min', 0):.1f} min\n"
            report += f"- Total VHT: {summary.get('total_vht_hours', 0):.1f} hours\n"
            report += f"- Total VKT: {summary.get('total_vkt_km', 0):.1f} km\n\n"
            
            los_dist = summary.get('los_distribution', {})
            if los_dist:
                report += "## Level of Service Distribution\n\n"
                for los, count in los_dist.items():
                    report += f"- LOS {los}: {count} links\n"
            
            return report
        
        else:  # text format
            report = "=" * 60 + "\n"
            report += f"TRANSPORTATION SIMULATION REPORT\n"
            report += "=" * 60 + "\n\n"
            report += f"Simulation: {self.name}\n"
            report += f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n"
            
            report += "-" * 60 + "\n"
            report += "NETWORK SUMMARY\n"
            report += "-" * 60 + "\n"
            if self.network:
                report += f"Total Nodes: {len(self.network.nodes)}\n"
                report += f"Total Links: {len(self.network.links)}\n"
                report += f"Total Zones: {len(self.network.zones)}\n"
                report += f"Total Transit Routes: {len(self.network.transit_routes)}\n"
            
            report += "\n" + "-" * 60 + "\n"
            report += "PERFORMANCE METRICS\n"
            report += "-" * 60 + "\n"
            report += f"Average Speed: {summary.get('average_speed_kmh', 0):.1f} km/h\n"
            report += f"Congestion Index: {summary.get('congestion_index', 0):.2f}\n"
            report += f"Delay per Vehicle: {summary.get('delay_per_vehicle_min', 0):.1f} minutes\n"
            report += f"Total VHT: {summary.get('total_vht_hours', 0):.1f} vehicle-hours\n"
            report += f"Total VKT: {summary.get('total_vkt_km', 0):.1f} vehicle-km\n"
            report += f"Links at Capacity: {summary.get('links_at_capacity', 0)}\n"
            
            los_dist = summary.get('los_distribution', {})
            if los_dist:
                report += "\nLevel of Service Distribution:\n"
                for los, count in los_dist.items():
                    report += f"  LOS {los}: {count} links\n"
            
            report += "\n" + "=" * 60 + "\n"
            
            return report
    
    def create_sample_network(self, size: str = 'small') -> None:
        """
        Create a sample network for testing/demonstration.
        
        Args:
            size: Network size ('small', 'medium', 'large')
        """
        self.initialize_network("Sample Network")
        
        if size == 'small':
            # Simple 4-zone grid network
            self._create_grid_network(2, 2)
        elif size == 'medium':
            # Medium 9-zone grid
            self._create_grid_network(3, 3)
        else:
            # Large 16-zone grid
            self._create_grid_network(4, 4)
        
        # Setup modes and demand
        self.setup_modes()
        self.setup_demand()
    
    def _create_grid_network(self, rows: int, cols: int) -> None:
        """Create a grid network with specified dimensions."""
        node_id = 0
        link_id = 0
        zone_id = 0
        
        # Create nodes
        node_grid = {}
        for i in range(rows):
            for j in range(cols):
                # Regular intersection node
                self.add_node(node_id, x=j*5, y=-i*5)
                node_grid[(i, j)] = node_id
                
                # Centroid node for zone
                centroid_id = node_id + 1000
                self.add_node(centroid_id, x=j*5+2, y=-i*5-2, 
                             node_type=NodeType.CENTROID, zone_id=zone_id)
                
                # Create zone
                self.add_zone(zone_id, name=f"Zone_{zone_id}", 
                             centroid_node_id=centroid_id,
                             population=1000*(i+j+1),
                             employment=500*(i+j+1))
                
                node_id += 1
                zone_id += 1
        
        # Create links (road network)
        for i in range(rows):
            for j in range(cols):
                current = node_grid[(i, j)]
                
                # Horizontal links
                if j < cols - 1:
                    right = node_grid[(i, j+1)]
                    self.add_link(link_id, current, right,
                                 length=5.0, free_flow_speed=50, capacity=1800,
                                 num_lanes=2, link_type=LinkType.ARTERIAL)
                    link_id += 1
                    
                    # Reverse direction
                    self.add_link(link_id, right, current,
                                 length=5.0, free_flow_speed=50, capacity=1800,
                                 num_lanes=2, link_type=LinkType.ARTERIAL)
                    link_id += 1
                
                # Vertical links
                if i < rows - 1:
                    down = node_grid[(i+1, j)]
                    self.add_link(link_id, current, down,
                                 length=5.0, free_flow_speed=50, capacity=1800,
                                 num_lanes=2, link_type=LinkType.ARTERIAL)
                    link_id += 1
                    
                    # Reverse direction
                    self.add_link(link_id, down, current,
                                 length=5.0, free_flow_speed=50, capacity=1800,
                                 num_lanes=2, link_type=LinkType.ARTERIAL)
                    link_id += 1
        
        # Add centroid connectors
        for i in range(rows):
            for j in range(cols):
                zone_num = i * cols + j
                centroid_id = node_grid[(i, j)] + 1000
                regular_node = node_grid[(i, j)]
                
                # Connector link
                self.add_link(link_id, centroid_id, regular_node,
                             length=2.0, free_flow_speed=30, capacity=3000,
                             num_lanes=1, link_type=LinkType.LOCAL,
                             modes_allowed={'car', 'taxi', 'bus'})
                link_id += 1
        
        # Add transit routes
        if rows >= 2 and cols >= 2:
            # Bus route along first row
            bus_stops = [node_grid[(0, j)] for j in range(cols)]
            self.add_transit_route(
                route_id=1,
                route_name="Bus Line 1",
                mode='bus',
                node_sequence=bus_stops,
                frequency=6.0,
                capacity_per_vehicle=80,
                travel_times=[5.0] * (cols - 1)
            )
            
            # Metro route along first column
            if rows >= 2:
                metro_stops = [node_grid[(i, 0)] for i in range(rows)]
                self.add_transit_route(
                    route_id=2,
                    route_name="Metro Line A",
                    mode='metro',
                    node_sequence=metro_stops,
                    frequency=12.0,
                    capacity_per_vehicle=200,
                    travel_times=[3.0] * (rows - 1)
                )
        
        # Generate OD matrix
        zones = list(range(rows * cols))
        self.generate_od_matrix(zones=zones, matrix_type='uniform', time_period='AM')
