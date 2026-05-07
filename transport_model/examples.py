#!/usr/bin/env python3
"""
Example Usage of Transportation Planning and Modeling Tool
===========================================================

This script demonstrates how to use the transport_model package
to create a transportation network, generate demand, and run simulations.
"""

import sys
sys.path.insert(0, '/workspace')

from transport_model import (
    TransportSimulator,
    TransportNetwork, Node, Link, Zone,
    CarMode, BusMode, MetroMode, BikeMode, WalkMode, TaxiMode,
    ODMatrix
)
from transport_model.network import LinkType, NodeType
from transport_model.demand import TripGenerationRates, GravityModelParameters


def example_basic_usage():
    """Basic usage example - Create a simple network and run assignment."""
    print("=" * 70)
    print("EXAMPLE 1: Basic Usage")
    print("=" * 70)
    
    # Create simulator
    sim = TransportSimulator("Basic Example")
    
    # Create sample network (automatically creates nodes, links, zones)
    sim.create_sample_network(size='small')
    
    print(f"\nNetwork created:")
    print(f"  - Nodes: {len(sim.network.nodes)}")
    print(f"  - Links: {len(sim.network.links)}")
    print(f"  - Zones: {len(sim.network.zones)}")
    print(f"  - Transit Routes: {len(sim.network.transit_routes)}")
    
    # Run simulation
    results = sim.run_simulation()
    
    # Generate report
    print("\n" + sim.report_results(format='text'))
    
    return sim


def example_custom_network():
    """Create a custom network from scratch."""
    print("\n" + "=" * 70)
    print("EXAMPLE 2: Custom Network")
    print("=" * 70)
    
    sim = TransportSimulator("Custom Network Example")
    
    # Initialize network
    sim.initialize_network("My City Network")
    
    # Add nodes (intersections)
    sim.add_node(1, x=0, y=0)
    sim.add_node(2, x=5, y=0)
    sim.add_node(3, x=10, y=0)
    sim.add_node(4, x=0, y=-5)
    sim.add_node(5, x=5, y=-5)
    sim.add_node(6, x=10, y=-5)
    
    # Add centroid nodes for zones
    sim.add_node(101, x=2, y=-2, node_type=NodeType.CENTROID, zone_id=1)
    sim.add_node(102, x=8, y=-2, node_type=NodeType.CENTROID, zone_id=2)
    sim.add_node(103, x=5, y=-7, node_type=NodeType.CENTROID, zone_id=3)
    
    # Add zones
    sim.add_zone(1, name="Downtown", centroid_node_id=101, 
                population=5000, employment=8000)
    sim.add_zone(2, name="Suburb East", centroid_node_id=102,
                population=3000, employment=2000)
    sim.add_zone(3, name="Suburb South", centroid_node_id=103,
                population=4000, employment=3000)
    
    # Add links (roads)
    link_id = 1
    
    # Horizontal roads
    sim.add_link(link_id, 1, 2, length=5, free_flow_speed=50, capacity=2000, num_lanes=2)
    link_id += 1
    sim.add_link(link_id, 2, 3, length=5, free_flow_speed=50, capacity=2000, num_lanes=2)
    link_id += 1
    sim.add_link(link_id, 4, 5, length=5, free_flow_speed=45, capacity=1800, num_lanes=2)
    link_id += 1
    sim.add_link(link_id, 5, 6, length=5, free_flow_speed=45, capacity=1800, num_lanes=2)
    link_id += 1
    
    # Vertical roads
    sim.add_link(link_id, 1, 4, length=5, free_flow_speed=45, capacity=1800, num_lanes=2)
    link_id += 1
    sim.add_link(link_id, 2, 5, length=5, free_flow_speed=45, capacity=1800, num_lanes=2)
    link_id += 1
    sim.add_link(link_id, 3, 6, length=5, free_flow_speed=45, capacity=1800, num_lanes=2)
    link_id += 1
    
    # Reverse directions
    sim.add_link(link_id, 2, 1, length=5, free_flow_speed=50, capacity=2000, num_lanes=2)
    link_id += 1
    sim.add_link(link_id, 3, 2, length=5, free_flow_speed=50, capacity=2000, num_lanes=2)
    link_id += 1
    sim.add_link(link_id, 5, 4, length=5, free_flow_speed=45, capacity=1800, num_lanes=2)
    link_id += 1
    sim.add_link(link_id, 6, 5, length=5, free_flow_speed=45, capacity=1800, num_lanes=2)
    link_id += 1
    sim.add_link(link_id, 4, 1, length=5, free_flow_speed=45, capacity=1800, num_lanes=2)
    link_id += 1
    sim.add_link(link_id, 5, 2, length=5, free_flow_speed=45, capacity=1800, num_lanes=2)
    link_id += 1
    sim.add_link(link_id, 6, 3, length=5, free_flow_speed=45, capacity=1800, num_lanes=2)
    link_id += 1
    
    # Centroid connectors
    sim.add_link(link_id, 101, 1, length=2, free_flow_speed=30, capacity=3000, modes_allowed={'car', 'bus'})
    link_id += 1
    sim.add_link(link_id, 101, 2, length=2, free_flow_speed=30, capacity=3000, modes_allowed={'car', 'bus'})
    link_id += 1
    sim.add_link(link_id, 102, 3, length=2, free_flow_speed=30, capacity=3000, modes_allowed={'car', 'bus'})
    link_id += 1
    sim.add_link(link_id, 102, 6, length=2, free_flow_speed=30, capacity=3000, modes_allowed={'car', 'bus'})
    link_id += 1
    sim.add_link(link_id, 103, 4, length=2, free_flow_speed=30, capacity=3000, modes_allowed={'car', 'bus'})
    link_id += 1
    sim.add_link(link_id, 103, 5, length=2, free_flow_speed=30, capacity=3000, modes_allowed={'car', 'bus'})
    link_id += 1
    
    # Add bus route
    sim.add_transit_route(
        route_id=1,
        route_name="Downtown Express",
        mode='bus',
        node_sequence=[1, 2, 3],
        frequency=8.0,
        capacity_per_vehicle=80,
        travel_times=[5.0, 5.0]
    )
    
    # Setup modes
    sim.setup_modes(['car', 'bus'])
    
    # Setup demand with custom parameters
    gen_rates = TripGenerationRates(
        residential_rate=4.0,
        employment_rate=3.0
    )
    gravity_params = GravityModelParameters(
        beta=0.03,
        calibration_iterations=15
    )
    sim.setup_demand(gen_rates=gen_rates, gravity_params=gravity_params)
    
    # Generate OD matrix
    sim.generate_od_matrix(matrix_type='uniform', time_period='AM')
    
    print(f"\nCustom network created:")
    print(f"  - Nodes: {len(sim.network.nodes)}")
    print(f"  - Links: {len(sim.network.links)}")
    print(f"  - Zones: {len(sim.network.zones)}")
    print(f"  - Bus Routes: {len(sim.network.transit_routes)}")
    
    # Run user equilibrium assignment
    print("\nRunning User Equilibrium Assignment...")
    sim.run_assignment(method='user_equilibrium', verbose=False)
    
    # Run transit assignment
    print("Running Transit Assignment...")
    sim.run_transit_assignment(mode='bus')
    
    # Report results
    print("\n" + sim.report_results(format='markdown'))
    
    return sim


def example_scenario_analysis():
    """Demonstrate scenario analysis capabilities."""
    print("\n" + "=" * 70)
    print("EXAMPLE 3: Scenario Analysis")
    print("=" * 70)
    
    sim = TransportSimulator("Scenario Analysis")
    sim.create_sample_network(size='medium')
    
    # Define scenarios
    scenarios = [
        {
            'name': 'Base Case',
            'modes': ['auto', 'transit']
        },
        {
            'name': 'High Demand (+20%)',
            'demand_factor': 1.2,
            'modes': ['auto', 'transit']
        },
        {
            'name': 'Capacity Reduction',
            'capacity_changes': {i: 0.8 for i in range(0, 10)},
            'modes': ['auto']
        }
    ]
    
    # Run all scenarios
    results = sim.run_simulation(scenarios=scenarios)
    
    # Compare results
    print("\n" + "=" * 70)
    print("SCENARIO COMPARISON")
    print("=" * 70)
    
    for scenario_name, scenario_results in results.items():
        print(f"\n{scenario_name}:")
        if 'auto' in scenario_results:
            summary = scenario_results['auto'].get('summary', {})
            print(f"  Average Speed: {summary.get('average_speed_kmh', 0):.1f} km/h")
            print(f"  Congestion Index: {summary.get('congestion_index', 0):.2f}")
            print(f"  Total VHT: {summary.get('total_vht_hours', 0):.1f} hours")
    
    return sim


def example_mode_choice():
    """Demonstrate mode choice modeling."""
    print("\n" + "=" * 70)
    print("EXAMPLE 4: Mode Choice Modeling")
    print("=" * 70)
    
    from transport_model.modes import ModeChoiceModel
    
    # Create mode choice model
    mcm = ModeChoiceModel()
    mcm.add_mode(CarMode())
    mcm.add_mode(BusMode())
    mcm.add_mode(MetroMode())
    mcm.add_mode(BikeMode())
    mcm.add_mode(WalkMode())
    
    # Example trip characteristics
    travel_times = {
        'car': 25.0,
        'bus': 35.0,
        'metro': 20.0,
        'bike': 40.0,
        'walk': 90.0
    }
    
    distances = {
        'car': 15.0,
        'bus': 17.0,
        'metro': 14.0,
        'bike': 13.0,
        'walk': 12.0
    }
    
    # Predict mode shares
    mode_shares = mcm.predict_mode_shares(travel_times, distances)
    
    print("\nPredicted Mode Shares:")
    print("-" * 40)
    for mode, share in sorted(mode_shares.items(), key=lambda x: x[1], reverse=True):
        print(f"  {mode:10s}: {share*100:5.1f}%")
    
    return mcm


def main():
    """Run all examples."""
    print("\n" + "=" * 70)
    print("TRANSPORTATION PLANNING AND MODELING TOOL - EXAMPLES")
    print("Inspired by Cube and PTV Visum")
    print("=" * 70)
    
    try:
        # Run examples
        sim1 = example_basic_usage()
        sim2 = example_custom_network()
        sim3 = example_scenario_analysis()
        mcm = example_mode_choice()
        
        print("\n" + "=" * 70)
        print("ALL EXAMPLES COMPLETED SUCCESSFULLY!")
        print("=" * 70)
        
    except Exception as e:
        print(f"\nError during execution: {e}")
        import traceback
        traceback.print_exc()
        return 1
    
    return 0


if __name__ == "__main__":
    exit(main())
