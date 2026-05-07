"""
Traffic Assignment Module
=========================

Implements traffic assignment algorithms for loading trips onto the network.
Supports both user equilibrium and system optimal assignment.
"""

import numpy as np
from typing import Dict, List, Optional, Tuple, Set
from collections import defaultdict
import heapq

from .network import TransportNetwork, Link
from .demand import ODMatrix
from .utils import TravelTimeFunctions, shortest_path_dijkstra


class TrafficAssignment:
    """
    Traffic assignment class implementing various assignment algorithms.
    
    Methods:
    - All-or-Nothing (AON): Simplest assignment, all flow on shortest path
    - User Equilibrium (UE): Wardrop's first principle using Frank-Wolfe
    - System Optimal (SO): Wardrop's second principle, minimizes total cost
    - Stochastic UE: Accounts for perception errors
    """
    
    def __init__(self, network: TransportNetwork, vdf_type: str = 'BPR'):
        self.network = network
        self.vdf_type = vdf_type  # Volume-delay function type
        self.convergence_threshold = 1e-4
        self.max_iterations = 100
        
        # Results storage
        self.link_flows: Dict[int, float] = {}
        self.link_times: Dict[int, float] = {}
        self.path_flows: Dict[Tuple[int, int], List[Tuple[List[int], float]]] = {}
        self.assignment_history: List[Dict] = []
    
    def reset(self) -> None:
        """Reset all link flows to zero."""
        self.network.reset_flows()
        self.link_flows = {lid: 0.0 for lid in self.network.links}
        self.link_times = {lid: link.travel_time for lid, link in self.network.links.items()}
        self.path_flows = {}
        self.assignment_history = []
    
    def _build_graph(self, mode: str = 'car') -> Dict[int, List[Tuple[int, float]]]:
        """
        Build graph representation for shortest path calculations.
        
        Args:
            mode: Transportation mode to consider for link permissions
        
        Returns:
            Adjacency list: {node_id: [(neighbor_id, cost), ...]}
        """
        graph = defaultdict(list)
        
        for link in self.network.links.values():
            if mode in link.modes_allowed:
                graph[link.from_node].append((link.to_node, link.travel_time))
        
        return dict(graph)
    
    def all_or_nothing(self, od_matrix: ODMatrix, mode: str = 'car') -> Dict[str, float]:
        """
        Perform All-or-Nothing assignment.
        
        All trips between each OD pair are assigned to the shortest path.
        
        Args:
            od_matrix: Origin-Destination matrix
            mode: Transportation mode
        
        Returns:
            Dictionary of link flows
        """
        self.reset()
        graph = self._build_graph(mode)
        
        zone_nodes = {}
        for zone_id, zone in self.network.zones.items():
            if zone.centroid_node_id is not None:
                zone_nodes[zone_id] = zone.centroid_node_id
        
        # Assign trips for each OD pair
        for i, origin_zone in enumerate(od_matrix.zones):
            for j, dest_zone in enumerate(od_matrix.zones):
                trips = od_matrix.matrix[i, j]
                
                if trips <= 0:
                    continue
                
                origin_node = zone_nodes.get(origin_zone)
                dest_node = zone_nodes.get(dest_zone)
                
                if origin_node is None or dest_node is None:
                    continue
                
                # Find shortest path
                path, cost = shortest_path_dijkstra(graph, origin_node, dest_node)
                
                if len(path) < 2:
                    continue
                
                # Store path flow
                od_key = (origin_zone, dest_zone)
                if od_key not in self.path_flows:
                    self.path_flows[od_key] = []
                self.path_flows[od_key].append((path, trips))
                
                # Add flow to all links in path
                for k in range(len(path) - 1):
                    from_n, to_n = path[k], path[k+1]
                    
                    # Find the link
                    for link_id in self.network.outgoing_links.get(from_n, []):
                        link = self.network.links[link_id]
                        if link.to_node == to_n:
                            link.flow += trips
                            break
        
        # Update travel times based on new flows
        self._update_link_times()
        
        # Store results
        self.link_flows = {lid: link.flow for lid, link in self.network.links.items()}
        self.link_times = {lid: link.travel_time for lid, link in self.network.links.items()}
        
        return self.link_flows
    
    def _update_link_times(self) -> None:
        """Update all link travel times based on current flows."""
        for link in self.network.links.values():
            link.update_travel_time(self.vdf_type)
    
    def user_equilibrium(self, od_matrix: ODMatrix, mode: str = 'car',
                        verbose: bool = True) -> Dict[str, float]:
        """
        Perform User Equilibrium assignment using Frank-Wolfe algorithm.
        
        Wardrop's First Principle: No traveler can reduce their travel time
        by unilaterally changing routes.
        
        Args:
            od_matrix: Origin-Destination matrix
            mode: Transportation mode
            verbose: Print iteration information
        
        Returns:
            Dictionary of equilibrium link flows
        """
        self.reset()
        graph = self._build_graph(mode)
        
        zone_nodes = {}
        for zone_id, zone in self.network.zones.items():
            if zone.centroid_node_id is not None:
                zone_nodes[zone_id] = zone.centroid_node_id
        
        # Initialize with AON assignment
        self.all_or_nothing(od_matrix, mode)
        
        obj_history = []
        
        for iteration in range(self.max_iterations):
            # Calculate current objective function value
            current_obj = self._calculate_objective()
            obj_history.append(current_obj)
            
            # Find auxiliary flows (AON based on current times)
            aux_flows = self._calculate_auxiliary_flows(od_matrix, zone_nodes, graph)
            
            # Determine step size using bisection line search
            step_size = self._line_search(aux_flows)
            
            # Update flows
            convergence_metric = 0.0
            for link_id, link in self.network.links.items():
                old_flow = link.flow
                new_flow = (1 - step_size) * old_flow + step_size * aux_flows.get(link_id, 0)
                link.flow = new_flow
                
                # Track convergence
                if old_flow > 0:
                    convergence_metric += abs(new_flow - old_flow) / old_flow
            
            # Update travel times
            self._update_link_times()
            
            # Check convergence
            convergence_metric /= max(len(self.network.links), 1)
            
            if verbose:
                print(f"Iteration {iteration + 1}: Objective = {current_obj:.2f}, "
                      f"Step = {step_size:.4f}, Conv = {convergence_metric:.6f}")
            
            if convergence_metric < self.convergence_threshold:
                if verbose:
                    print(f"Converged after {iteration + 1} iterations")
                break
        
        # Store final results
        self.link_flows = {lid: link.flow for lid, link in self.network.links.items()}
        self.link_times = {lid: link.travel_time for lid, link in self.network.links.items()}
        
        # Store history
        self.assignment_history = {
            'iterations': len(obj_history),
            'objective_history': obj_history,
            'final_objective': obj_history[-1] if obj_history else None
        }
        
        return self.link_flows
    
    def _calculate_auxiliary_flows(self, od_matrix: ODMatrix,
                                   zone_nodes: Dict[int, int],
                                   graph: Dict[int, List[Tuple[int, float]]]
                                   ) -> Dict[int, float]:
        """
        Calculate auxiliary flows for Frank-Wolfe algorithm.
        
        This is an AON assignment based on current link travel times.
        """
        aux_flows = {lid: 0.0 for lid in self.network.links}
        
        for i, origin_zone in enumerate(od_matrix.zones):
            for j, dest_zone in enumerate(od_matrix.zones):
                trips = od_matrix.matrix[i, j]
                
                if trips <= 0:
                    continue
                
                origin_node = zone_nodes.get(origin_zone)
                dest_node = zone_nodes.get(dest_zone)
                
                if origin_node is None or dest_node is None:
                    continue
                
                # Find shortest path with current travel times
                path, _ = shortest_path_dijkstra(graph, origin_node, dest_node)
                
                if len(path) < 2:
                    continue
                
                # Add flow to all links in path
                for k in range(len(path) - 1):
                    from_n, to_n = path[k], path[k+1]
                    
                    for link_id in self.network.outgoing_links.get(from_n, []):
                        link = self.network.links[link_id]
                        if link.to_node == to_n:
                            aux_flows[link_id] += trips
                            break
        
        return aux_flows
    
    def _calculate_objective(self) -> float:
        """
        Calculate Beckmann transformation objective function.
        
        Z = sum(integral from 0 to x_a of t_a(w) dw) for all links a
        """
        obj = 0.0
        
        for link in self.network.links.values():
            if link.flow > 0:
                # Integral of BPR function
                t0 = link.free_flow_time
                cap = link.capacity * link.num_lanes
                x = link.flow
                
                if cap > 0:
                    # ∫t(w)dw from 0 to x for BPR: t0*(x + alpha*x^(beta+1)/(cap^beta*(beta+1)))
                    alpha, beta = 0.15, 4.0
                    integral = t0 * (x + alpha * (x ** (beta + 1)) / (cap ** beta * (beta + 1)))
                    obj += integral
        
        return obj
    
    def _line_search(self, aux_flows: Dict[int, float]) -> float:
        """
        Find optimal step size using bisection method.
        
        Args:
            aux_flows: Auxiliary flow solution
        
        Returns:
            Optimal step size between 0 and 1
        """
        alpha_low, alpha_high = 0.0, 1.0
        
        for _ in range(10):  # Max 10 bisection iterations
            alpha_mid = (alpha_low + alpha_high) / 2
            
            # Calculate derivative at alpha_mid
            deriv = self._calculate_directional_derivative(alpha_mid, aux_flows)
            
            if abs(deriv) < 1e-6:
                return alpha_mid
            
            if deriv > 0:
                alpha_high = alpha_mid
            else:
                alpha_low = alpha_mid
        
        return (alpha_low + alpha_high) / 2
    
    def _calculate_directional_derivative(self, alpha: float, 
                                         aux_flows: Dict[int, float]) -> float:
        """
        Calculate directional derivative for line search.
        """
        deriv = 0.0
        
        for link_id, link in self.network.links.items():
            x_current = link.flow
            x_aux = aux_flows.get(link_id, 0)
            x_alpha = (1 - alpha) * x_current + alpha * x_aux
            
            # Derivative of BPR: t0 * (1 + alpha*(x/cap)^beta)
            t0 = link.free_flow_time
            cap = link.capacity * link.num_lanes
            
            if cap > 0:
                t_alpha = t0 * (1 + 0.15 * (x_alpha / cap) ** 4)
                deriv += (x_aux - x_current) * t_alpha
        
        return deriv
    
    def system_optimal(self, od_matrix: ODMatrix, mode: str = 'car',
                      verbose: bool = True) -> Dict[str, float]:
        """
        Perform System Optimal assignment.
        
        Wardrop's Second Principle: Minimize total system travel time.
        Uses marginal social cost instead of individual travel time.
        
        Args:
            od_matrix: Origin-Destination matrix
            mode: Transportation mode
            verbose: Print iteration information
        
        Returns:
            Dictionary of SO link flows
        """
        # For SO, we use modified costs (marginal social cost)
        # MSC = t(x) + x * dt/dx
        
        self.reset()
        graph = self._build_graph(mode)
        
        zone_nodes = {}
        for zone_id, zone in self.network.zones.items():
            if zone.centroid_node_id is not None:
                zone_nodes[zone_id] = zone.centroid_node_id
        
        # Iterative process similar to UE but with MSC
        for iteration in range(self.max_iterations):
            # Calculate MSC for each link
            msc_graph = self._calculate_msc_graph(graph)
            
            # AON assignment using MSC
            aux_flows = self._calculate_auxiliary_flows_msc(od_matrix, zone_nodes, msc_graph)
            
            # Line search and update (similar to UE)
            step_size = self._line_search(aux_flows)
            
            convergence_metric = 0.0
            for link_id, link in self.network.links.items():
                old_flow = link.flow
                new_flow = (1 - step_size) * old_flow + step_size * aux_flows.get(link_id, 0)
                link.flow = new_flow
                
                if old_flow > 0:
                    convergence_metric += abs(new_flow - old_flow) / old_flow
            
            self._update_link_times()
            convergence_metric /= max(len(self.network.links), 1)
            
            if verbose:
                print(f"SO Iteration {iteration + 1}: Step = {step_size:.4f}, "
                      f"Conv = {convergence_metric:.6f}")
            
            if convergence_metric < self.convergence_threshold:
                break
        
        self.link_flows = {lid: link.flow for lid, link in self.network.links.items()}
        self.link_times = {lid: link.travel_time for lid, link in self.network.links.items()}
        
        return self.link_flows
    
    def _calculate_msc_graph(self, graph: Dict[int, List[Tuple[int, float]]]
                            ) -> Dict[int, List[Tuple[int, float]]]:
        """Calculate marginal social cost graph."""
        msc_graph = defaultdict(list)
        
        for link in self.network.links.values():
            # MSC = t(x) + x * dt/dx
            # For BPR: MSC = t0 * (1 + 5*alpha*(x/cap)^4)
            t0 = link.free_flow_time
            cap = link.capacity * link.num_lanes
            alpha = 0.15
            
            if cap > 0:
                vc = link.flow / cap
                msc = t0 * (1 + 5 * alpha * (vc ** 4))
            else:
                msc = link.travel_time
            
            msc_graph[link.from_node].append((link.to_node, msc))
        
        return dict(msc_graph)
    
    def _calculate_auxiliary_flows_msc(self, od_matrix: ODMatrix,
                                       zone_nodes: Dict[int, int],
                                       msc_graph: Dict[int, List[Tuple[int, float]]]
                                       ) -> Dict[int, float]:
        """Calculate auxiliary flows using MSC costs."""
        aux_flows = {lid: 0.0 for lid in self.network.links}
        
        for i, origin_zone in enumerate(od_matrix.zones):
            for j, dest_zone in enumerate(od_matrix.zones):
                trips = od_matrix.matrix[i, j]
                
                if trips <= 0:
                    continue
                
                origin_node = zone_nodes.get(origin_zone)
                dest_node = zone_nodes.get(dest_zone)
                
                if origin_node is None or dest_node is None:
                    continue
                
                path, _ = shortest_path_dijkstra(msc_graph, origin_node, dest_node)
                
                if len(path) < 2:
                    continue
                
                for k in range(len(path) - 1):
                    from_n, to_n = path[k], path[k+1]
                    
                    for link_id in self.network.outgoing_links.get(from_n, []):
                        link = self.network.links[link_id]
                        if link.to_node == to_n:
                            aux_flows[link_id] += trips
                            break
        
        return aux_flows
    
    def stochastic_ue(self, od_matrix: ODMatrix, mode: str = 'car',
                     dispersion: float = 0.1, n_iterations: int = 5
                     ) -> Dict[str, float]:
        """
        Perform Stochastic User Equilibrium assignment.
        
        Accounts for travelers' imperfect perception of travel times.
        Uses logit-based route choice.
        
        Args:
            od_matrix: OD matrix
            mode: Transportation mode
            dispersion: Dispersion parameter (higher = more randomness)
            n_iterations: Number of iterations
        
        Returns:
            Dictionary of link flows
        """
        self.reset()
        graph = self._build_graph(mode)
        
        zone_nodes = {}
        for zone_id, zone in self.network.zones.items():
            if zone.centroid_node_id is not None:
                zone_nodes[zone_id] = zone.centroid_node_id
        
        for iteration in range(n_iterations):
            # For each OD pair, find multiple paths and distribute flow
            for i, origin_zone in enumerate(od_matrix.zones):
                for j, dest_zone in enumerate(od_matrix.zones):
                    trips = od_matrix.matrix[i, j]
                    
                    if trips <= 0:
                        continue
                    
                    origin_node = zone_nodes.get(origin_zone)
                    dest_node = zone_nodes.get(dest_zone)
                    
                    if origin_node is None or dest_node is None:
                        continue
                    
                    # Find K shortest paths
                    k_paths = self._find_k_shortest_paths(graph, origin_node, dest_node, k=3)
                    
                    if not k_paths:
                        continue
                    
                    # Calculate logit probabilities based on perceived costs
                    costs = [cost for _, cost in k_paths]
                    probs = self._logit_choice(costs, dispersion)
                    
                    # Distribute flow across paths
                    for (path, _), prob in zip(k_paths, probs):
                        flow_on_path = trips * prob
                        
                        for k in range(len(path) - 1):
                            from_n, to_n = path[k], path[k+1]
                            
                            for link_id in self.network.outgoing_links.get(from_n, []):
                                link = self.network.links[link_id]
                                if link.to_node == to_n:
                                    link.flow += flow_on_path
                                    break
            
            # Update travel times
            self._update_link_times()
        
        self.link_flows = {lid: link.flow for lid, link in self.network.links.items()}
        self.link_times = {lid: link.travel_time for lid, link in self.network.links.items()}
        
        return self.link_flows
    
    def _find_k_shortest_paths(self, graph: Dict[int, List[Tuple[int, float]]],
                              source: int, target: int, k: int = 3
                              ) -> List[Tuple[List[int], float]]:
        """Find K shortest paths using a simplified approach."""
        paths = []
        
        # First shortest path
        path1, cost1 = shortest_path_dijkstra(graph, source, target)
        if path1:
            paths.append((path1, cost1))
        
        # For additional paths, remove links from first path and re-find
        if len(paths) > 0 and k > 1:
            # Create modified graph without first path links
            for offset in range(1, k):
                modified_graph = defaultdict(list)
                for node, neighbors in graph.items():
                    for neighbor, cost in neighbors:
                        # Check if this edge is in the first path
                        is_in_path = False
                        for i in range(len(path1) - 1):
                            if path1[i] == node and path1[i+1] == neighbor:
                                is_in_path = True
                                break
                        
                        if not is_in_path:
                            modified_graph[node].append((neighbor, cost))
                
                path, cost = shortest_path_dijkstra(dict(modified_graph), source, target)
                if path:
                    paths.append((path, cost))
        
        return paths[:k]
    
    def _logit_choice(self, costs: List[float], dispersion: float) -> List[float]:
        """Calculate logit choice probabilities."""
        if not costs:
            return []
        
        # Convert to utilities (negative costs)
        utilities = [-dispersion * c for c in costs]
        
        # Numerical stability
        max_util = max(utilities)
        exp_utils = [np.exp(u - max_util) for u in utilities]
        sum_exp = sum(exp_utils)
        
        if sum_exp == 0:
            return [1.0 / len(costs)] * len(costs)
        
        return [e / sum_exp for e in exp_utils]
    
    def get_results_summary(self) -> Dict:
        """Get summary of assignment results."""
        from .utils import PerformanceMetrics
        
        return PerformanceMetrics.calculate_network_summary(self.network)


class TransitAssignment:
    """
    Transit assignment for public transportation modes.
    
    Implements frequency-based transit assignment considering:
    - Waiting time at stops
    - In-vehicle time
    - Transfer penalties
    - Capacity constraints
    """
    
    def __init__(self, network: TransportNetwork):
        self.network = network
        self.waiting_time_factor = 0.5  # Half of headway for random arrival
        self.transfer_penalty = 5.0  # minutes equivalent
    
    def assign_transit_demand(self, od_matrix: ODMatrix, mode: str = 'bus'
                             ) -> Dict[str, float]:
        """
        Assign transit demand to routes.
        
        Uses a frequency-based approach where passengers choose
        routes based on expected travel time including waiting.
        
        Args:
            od_matrix: OD matrix for transit demand
            mode: Transit mode ('bus' or 'metro')
        
        Returns:
            Dictionary of route loads
        """
        route_loads = {rid: 0.0 for rid in self.network.transit_routes}
        
        zone_nodes = {}
        for zone_id, zone in self.network.zones.items():
            if zone.centroid_node_id is not None:
                zone_nodes[zone_id] = zone.centroid_node_id
        
        # Filter routes by mode
        relevant_routes = [r for r in self.network.transit_routes.values() 
                          if r.mode == mode]
        
        # Build transit network graph
        transit_graph = self._build_transit_graph(relevant_routes)
        
        # Assign each OD pair
        for i, origin_zone in enumerate(od_matrix.zones):
            for j, dest_zone in enumerate(od_matrix.zones):
                passengers = od_matrix.matrix[i, j]
                
                if passengers <= 0:
                    continue
                
                origin_node = zone_nodes.get(origin_zone)
                dest_node = zone_nodes.get(dest_zone)
                
                if origin_node is None or dest_node is None:
                    continue
                
                # Find best transit path
                path, route_sequence, cost = self._find_transit_path(
                    transit_graph, origin_node, dest_node, relevant_routes
                )
                
                if not path:
                    continue
                
                # Add passengers to each route used
                for route_id in route_sequence:
                    route_loads[route_id] += passengers
        
        return route_loads
    
    def _build_transit_graph(self, routes: List) -> Dict[int, List[Tuple[int, float, int]]]:
        """
        Build graph for transit network.
        
        Returns adjacency list with (neighbor, cost, route_id) tuples.
        """
        graph = defaultdict(list)
        
        for route in routes:
            # Calculate headway from frequency
            headway = 60.0 / max(route.frequency, 0.1)  # minutes
            wait_time = headway * self.waiting_time_factor
            
            # Add edges for each segment of the route
            for i in range(len(route.node_sequence) - 1):
                from_node = route.node_sequence[i]
                to_node = route.node_sequence[i + 1]
                travel_time = route.travel_times[i] if i < len(route.travel_times) else 5.0
                
                # Total cost includes waiting time at origin
                total_cost = wait_time + travel_time
                
                graph[from_node].append((to_node, total_cost, route.route_id))
        
        return dict(graph)
    
    def _find_transit_path(self, graph: Dict, source: int, target: int,
                          routes: List) -> Tuple[List[int], List[int], float]:
        """
        Find best transit path including transfers.
        
        Returns: (node_path, route_sequence, total_cost)
        """
        # Extended Dijkstra that tracks routes
        # State: (cost, node, current_route, path, route_sequence)
        pq = [(0, source, None, [source], [])]
        visited = set()
        
        while pq:
            cost, node, current_route, path, route_seq = heapq.heappop(pq)
            
            state = (node, current_route)
            if state in visited:
                continue
            
            visited.add(state)
            
            if node == target:
                return path, route_seq, cost
            
            for neighbor, edge_cost, route_id in graph.get(node, []):
                if neighbor not in visited or (neighbor, route_id) not in visited:
                    new_cost = cost + edge_cost
                    
                    # Add transfer penalty if changing routes
                    if current_route is not None and current_route != route_id:
                        new_cost += self.transfer_penalty
                    
                    new_route_seq = route_seq.copy()
                    if route_id not in new_route_seq:
                        new_route_seq.append(route_id)
                    
                    heapq.heappush(pq, (new_cost, neighbor, route_id, 
                                       path + [neighbor], new_route_seq))
        
        return [], [], float('inf')
    
    def calculate_transit_metrics(self, route_loads: Dict[int, float]) -> Dict:
        """Calculate transit performance metrics."""
        metrics = {
            'total_passengers': sum(route_loads.values()),
            'routes_with_load': sum(1 for load in route_loads.values() if load > 0),
            'avg_load_per_route': np.mean(list(route_loads.values())) if route_loads else 0,
            'max_load': max(route_loads.values()) if route_loads else 0,
            'route_details': {}
        }
        
        for route_id, load in route_loads.items():
            route = self.network.transit_routes.get(route_id)
            if route:
                capacity = route.frequency * route.capacity_per_vehicle
                metrics['route_details'][route_id] = {
                    'load': load,
                    'capacity': capacity,
                    'load_factor': load / max(capacity, 1),
                    'route_name': route.route_name
                }
        
        return metrics
