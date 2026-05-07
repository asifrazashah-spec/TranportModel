"""
Network Module
==============

Defines the core network data structures for transportation modeling.
Includes nodes (intersections), links (road segments), and zones (traffic analysis zones).
"""

import numpy as np
from typing import Dict, List, Optional, Tuple, Set
from dataclasses import dataclass, field
from enum import Enum


class LinkType(Enum):
    """Types of transportation links."""
    HIGHWAY = "highway"
    ARTERIAL = "arterial"
    COLLECTOR = "collector"
    LOCAL = "local"
    BIKE_PATH = "bike_path"
    SIDEWALK = "sidewalk"
    BUS_ROUTE = "bus_route"
    METRO_LINE = "metro_line"
    TRANSFER = "transfer"  # For mode transfers


class NodeType(Enum):
    """Types of network nodes."""
    INTERSECTION = "intersection"
    CENTROID = "centroid"  # Zone centroid
    TRANSIT_STATION = "transit_station"
    TRANSFER_POINT = "transfer_point"


@dataclass
class Node:
    """
    Represents a node in the transportation network.
    
    Attributes:
        node_id: Unique identifier for the node
        x: X coordinate (e.g., longitude or projected coordinate)
        y: Y coordinate (e.g., latitude or projected coordinate)
        node_type: Type of node (intersection, centroid, station, etc.)
        zone_id: Associated zone ID (for centroid nodes)
        attributes: Additional attributes dictionary
    """
    node_id: int
    x: float = 0.0
    y: float = 0.0
    node_type: NodeType = NodeType.INTERSECTION
    zone_id: Optional[int] = None
    attributes: Dict = field(default_factory=dict)
    
    def __post_init__(self):
        if self.attributes is None:
            self.attributes = {}
    
    def distance_to(self, other: 'Node') -> float:
        """Calculate Euclidean distance to another node."""
        return np.sqrt((self.x - other.x)**2 + (self.y - other.y)**2)
    
    def __hash__(self):
        return hash(self.node_id)
    
    def __eq__(self, other):
        if isinstance(other, Node):
            return self.node_id == other.node_id
        return False


@dataclass
class Link:
    """
    Represents a link (edge) in the transportation network.
    
    Attributes:
        link_id: Unique identifier for the link
        from_node: Starting node ID
        to_node: Ending node ID
        length: Length of the link (in meters or km)
        free_flow_speed: Free-flow speed (km/h)
        capacity: Capacity (vehicles/hour or passengers/hour)
        num_lanes: Number of lanes
        link_type: Type of link
        modes_allowed: Set of transportation modes allowed on this link
        attributes: Additional attributes dictionary
    """
    link_id: int
    from_node: int
    to_node: int
    length: float = 1.0  # km
    free_flow_speed: float = 50.0  # km/h
    capacity: float = 1800.0  # veh/h per lane
    num_lanes: float = 1.0
    link_type: LinkType = LinkType.LOCAL
    modes_allowed: Set[str] = field(default_factory=lambda: {'car'})
    attributes: Dict = field(default_factory=dict)
    
    # State variables (updated during assignment)
    flow: float = 0.0  # Current flow
    travel_time: float = 0.0  # Current travel time
    vht: float = 0.0  # Vehicle hours traveled
    vkt: float = 0.0  # Vehicle kilometers traveled
    
    def __post_init__(self):
        if self.modes_allowed is None:
            self.modes_allowed = {'car'}
        if self.attributes is None:
            self.attributes = {}
        # Initialize travel time based on free-flow conditions
        self.travel_time = self.length / max(self.free_flow_speed, 0.01) * 60  # minutes
    
    @property
    def free_flow_time(self) -> float:
        """Calculate free-flow travel time in minutes."""
        if self.free_flow_speed <= 0:
            return float('inf')
        return (self.length / self.free_flow_speed) * 60
    
    @property
    def volume_capacity_ratio(self) -> float:
        """Calculate volume-to-capacity ratio."""
        total_capacity = self.capacity * self.num_lanes
        if total_capacity <= 0:
            return float('inf')
        return self.flow / total_capacity
    
    def update_travel_time(self, travel_time_func='BPR'):
        """Update travel time using specified function."""
        if travel_time_func == 'BPR':
            self.travel_time = TravelTimeFunctions.bpr(
                self.free_flow_time,
                self.flow,
                self.capacity * self.num_lanes
            )
        elif travel_time_func == 'CONICAL':
            self.travel_time = TravelTimeFunctions.conical(
                self.free_flow_time,
                self.flow,
                self.capacity * self.num_lanes
            )
        
        # Update VHT and VKT
        self.vht = self.flow * self.travel_time / 60  # hours
        self.vkt = self.flow * self.length  # km
    
    def __hash__(self):
        return hash(self.link_id)
    
    def __eq__(self, other):
        if isinstance(other, Link):
            return self.link_id == other.link_id
        return False


@dataclass
class Zone:
    """
    Represents a Traffic Analysis Zone (TAZ).
    
    Attributes:
        zone_id: Unique identifier for the zone
        name: Zone name
        centroid_node_id: ID of the centroid node
        area: Area of the zone (sq km)
        population: Population in the zone
        employment: Employment in the zone
        attributes: Additional attributes dictionary
    """
    zone_id: int
    name: str = ""
    centroid_node_id: Optional[int] = None
    area: float = 0.0
    population: int = 0
    employment: int = 0
    attributes: Dict = field(default_factory=dict)
    
    def __post_init__(self):
        if self.attributes is None:
            self.attributes = {}
    
    def __hash__(self):
        return hash(self.zone_id)
    
    def __eq__(self, other):
        if isinstance(other, Zone):
            return self.zone_id == other.zone_id
        return False


@dataclass
class TransitRoute:
    """
    Represents a transit route (bus line or metro line).
    
    Attributes:
        route_id: Unique identifier for the route
        route_name: Name/number of the route
        mode: Mode type ('bus' or 'metro')
        node_sequence: Ordered list of node IDs along the route
        frequency: Service frequency (vehicles/hour)
        capacity_per_vehicle: Capacity per vehicle
        travel_times: Travel times between consecutive stops
    """
    route_id: int
    route_name: str
    mode: str
    node_sequence: List[int]
    frequency: float = 4.0  # vehicles per hour
    capacity_per_vehicle: float = 80.0
    travel_times: List[float] = field(default_factory=list)
    
    def __post_init__(self):
        if self.travel_times is None or len(self.travel_times) == 0:
            # Default: estimate based on distance
            self.travel_times = [5.0] * (len(self.node_sequence) - 1)
    
    @property
    def cycle_time(self) -> float:
        """Total round-trip time including layover."""
        total_travel = sum(self.travel_times) * 2
        layover = total_travel * 0.1  # 10% layover
        return total_travel + layover
    
    @property
    def vehicles_required(self) -> int:
        """Number of vehicles required for this frequency."""
        return int(np.ceil(self.frequency * self.cycle_time / 60))


class TransportNetwork:
    """
    Main class representing the transportation network.
    
    Contains nodes, links, zones, and transit routes.
    Provides methods for network manipulation and analysis.
    """
    
    def __init__(self, name: str = "Transport Network"):
        self.name = name
        self.nodes: Dict[int, Node] = {}
        self.links: Dict[int, Link] = {}
        self.zones: Dict[int, Zone] = {}
        self.transit_routes: Dict[int, TransitRoute] = {}
        
        # Adjacency structures for efficient graph operations
        self.adjacency_list: Dict[int, List[int]] = {}  # node_id -> list of neighbor node_ids
        self.outgoing_links: Dict[int, List[int]] = {}  # node_id -> list of outgoing link_ids
        self.incoming_links: Dict[int, List[int]] = {}  # node_id -> list of incoming link_ids
        
        # Network statistics
        self._stats = {
            'total_nodes': 0,
            'total_links': 0,
            'total_zones': 0,
            'total_routes': 0
        }
    
    def add_node(self, node: Node) -> None:
        """Add a node to the network."""
        self.nodes[node.node_id] = node
        self.adjacency_list[node.node_id] = []
        self.outgoing_links[node.node_id] = []
        self.incoming_links[node.node_id] = []
        self._stats['total_nodes'] += 1
    
    def add_link(self, link: Link) -> None:
        """Add a link to the network."""
        self.links[link.link_id] = link
        
        # Update adjacency structures
        if link.from_node not in self.adjacency_list:
            self.adjacency_list[link.from_node] = []
        if link.to_node not in self.adjacency_list:
            self.adjacency_list[link.to_node] = []
        
        self.adjacency_list[link.from_node].append(link.to_node)
        
        if link.from_node not in self.outgoing_links:
            self.outgoing_links[link.from_node] = []
        self.outgoing_links[link.from_node].append(link.link_id)
        
        if link.to_node not in self.incoming_links:
            self.incoming_links[link.to_node] = []
        self.incoming_links[link.to_node].append(link.link_id)
        
        self._stats['total_links'] += 1
    
    def add_zone(self, zone: Zone) -> None:
        """Add a traffic analysis zone to the network."""
        self.zones[zone.zone_id] = zone
        self._stats['total_zones'] += 1
    
    def add_transit_route(self, route: TransitRoute) -> None:
        """Add a transit route to the network."""
        self.transit_routes[route.route_id] = route
        self._stats['total_routes'] += 1
    
    def remove_node(self, node_id: int) -> bool:
        """Remove a node and all associated links."""
        if node_id not in self.nodes:
            return False
        
        # Remove all links connected to this node
        links_to_remove = []
        for link_id, link in self.links.items():
            if link.from_node == node_id or link.to_node == node_id:
                links_to_remove.append(link_id)
        
        for link_id in links_to_remove:
            self.remove_link(link_id)
        
        # Remove node
        del self.nodes[node_id]
        if node_id in self.adjacency_list:
            del self.adjacency_list[node_id]
        if node_id in self.outgoing_links:
            del self.outgoing_links[node_id]
        if node_id in self.incoming_links:
            del self.incoming_links[node_id]
        
        self._stats['total_nodes'] -= 1
        return True
    
    def remove_link(self, link_id: int) -> bool:
        """Remove a link from the network."""
        if link_id not in self.links:
            return False
        
        link = self.links[link_id]
        
        # Update adjacency structures
        if link.to_node in self.adjacency_list.get(link.from_node, []):
            self.adjacency_list[link.from_node].remove(link.to_node)
        
        if link_id in self.outgoing_links.get(link.from_node, []):
            self.outgoing_links[link.from_node].remove(link_id)
        
        if link_id in self.incoming_links.get(link.to_node, []):
            self.incoming_links[link.to_node].remove(link_id)
        
        del self.links[link_id]
        self._stats['total_links'] -= 1
        return True
    
    def get_link(self, link_id: int) -> Optional[Link]:
        """Get a link by ID."""
        return self.links.get(link_id)
    
    def get_node(self, node_id: int) -> Optional[Node]:
        """Get a node by ID."""
        return self.nodes.get(node_id)
    
    def get_neighbors(self, node_id: int) -> List[int]:
        """Get neighboring nodes."""
        return self.adjacency_list.get(node_id, [])
    
    def get_outgoing_links(self, node_id: int) -> List[Link]:
        """Get all outgoing links from a node."""
        link_ids = self.outgoing_links.get(node_id, [])
        return [self.links[lid] for lid in link_ids if lid in self.links]
    
    def get_path_links(self, path: List[int]) -> List[Link]:
        """Get links corresponding to a path (sequence of node IDs)."""
        links = []
        for i in range(len(path) - 1):
            from_node = path[i]
            to_node = path[i + 1]
            
            # Find the link between these nodes
            found = False
            for link_id in self.outgoing_links.get(from_node, []):
                link = self.links[link_id]
                if link.to_node == to_node:
                    links.append(link)
                    found = True
                    break
            
            if not found:
                raise ValueError(f"No link found from node {from_node} to {to_node}")
        
        return links
    
    def calculate_path_cost(self, path: List[int], mode: str = 'car') -> float:
        """Calculate total cost (travel time) for a path."""
        if len(path) < 2:
            return 0.0
        
        total_cost = 0.0
        for i in range(len(path) - 1):
            from_node = path[i]
            to_node = path[i + 1]
            
            for link_id in self.outgoing_links.get(from_node, []):
                link = self.links[link_id]
                if link.to_node == to_node:
                    if mode in link.modes_allowed:
                        total_cost += link.travel_time
                    else:
                        total_cost += float('inf')  # Mode not allowed
                    break
        
        return total_cost
    
    def reset_flows(self) -> None:
        """Reset all link flows to zero."""
        for link in self.links.values():
            link.flow = 0.0
            link.update_travel_time()
    
    def get_network_statistics(self) -> Dict:
        """Get summary statistics about the network."""
        stats = self._stats.copy()
        
        # Calculate additional statistics
        total_length = sum(link.length for link in self.links.values())
        avg_free_flow_speed = np.mean([link.free_flow_speed for link in self.links.values()]) if self.links else 0
        total_capacity = sum(link.capacity * link.num_lanes for link in self.links.values())
        
        stats['total_network_length_km'] = total_length
        stats['avg_free_flow_speed_kmh'] = avg_free_flow_speed
        stats['total_capacity_veh_h'] = total_capacity
        stats['connectivity'] = len(self.links) / max(len(self.nodes), 1)
        
        return stats
    
    def export_to_dict(self) -> Dict:
        """Export network to dictionary format."""
        return {
            'name': self.name,
            'nodes': {nid: vars(n) for nid, n in self.nodes.items()},
            'links': {lid: {k: v for k, v in vars(l).items() 
                           if k not in ['flow', 'travel_time', 'vht', 'vkt']} 
                      for lid, l in self.links.items()},
            'zones': {zid: vars(z) for zid, z in self.zones.items()},
            'transit_routes': {rid: vars(r) for rid, r in self.transit_routes.items()}
        }
    
    @classmethod
    def create_from_dict(cls, data: Dict) -> 'TransportNetwork':
        """Create a network from dictionary data."""
        network = cls(name=data.get('name', 'Transport Network'))
        
        # Add nodes
        for node_data in data.get('nodes', {}).values():
            node = Node(**node_data)
            network.add_node(node)
        
        # Add links
        for link_data in data.get('links', {}).values():
            # Convert modes_allowed from list to set if needed
            if 'modes_allowed' in link_data and isinstance(link_data['modes_allowed'], list):
                link_data['modes_allowed'] = set(link_data['modes_allowed'])
            link = Link(**link_data)
            network.add_link(link)
        
        # Add zones
        for zone_data in data.get('zones', {}).values():
            zone = Zone(**zone_data)
            network.add_zone(zone)
        
        # Add transit routes
        for route_data in data.get('transit_routes', {}).values():
            route = TransitRoute(**route_data)
            network.add_transit_route(route)
        
        return network


# Import here to avoid circular imports
from .utils import TravelTimeFunctions
