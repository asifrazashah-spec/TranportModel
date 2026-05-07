"""
Transportation Planning and Modeling Tool
==========================================

A professional transportation simulation tool inspired by industry-leading software 
like Cube and PTV Visum. This tool supports multi-modal transportation planning including:
- Car (private vehicles)
- Taxi (ride-hailing services)
- Biking (bicycle infrastructure)
- Walking (pedestrian networks)
- Bus (public transit)
- Metro (rail transit)

Features:
- Network representation with nodes and links
- Multi-modal route choice modeling
- Traffic assignment (User Equilibrium using Frank-Wolfe algorithm)
- Transit assignment with frequency-based approach
- Demand modeling with OD matrices
- Performance metrics and visualization

Author: Transportation Modeling Team
Version: 1.0.0
"""

from .network import TransportNetwork, Node, Link, Zone
from .modes import Mode, CarMode, TaxiMode, BikeMode, WalkMode, BusMode, MetroMode
from .demand import DemandModel, ODMatrix
from .assignment import TrafficAssignment, TransitAssignment
from .simulator import TransportSimulator
from .utils import TravelTimeFunctions, PerformanceMetrics

__version__ = '1.0.0'
__author__ = 'Transportation Modeling Team'

__all__ = [
    # Core classes
    'TransportNetwork',
    'Node',
    'Link', 
    'Zone',
    
    # Mode classes
    'Mode',
    'CarMode',
    'TaxiMode',
    'BikeMode',
    'WalkMode',
    'BusMode',
    'MetroMode',
    
    # Demand classes
    'DemandModel',
    'ODMatrix',
    
    # Assignment classes
    'TrafficAssignment',
    'TransitAssignment',
    
    # Simulator
    'TransportSimulator',
    
    # Utilities
    'TravelTimeFunctions',
    'PerformanceMetrics'
]
