# Transportation Planning and Modeling Tool

A professional, comprehensive transportation simulation framework inspired by industry-leading software like **Cube** and **PTV Visum**. This tool provides multi-modal transportation planning capabilities for urban and regional analysis.

## Features

### Supported Transportation Modes
- 🚗 **Car** - Private vehicles with congestion modeling
- 🚕 **Taxi** - Ride-hailing services with wait times
- 🚲 **Bike** - Bicycle infrastructure with weather/elevation factors
- 🚶 **Walk** - Pedestrian networks
- 🚌 **Bus** - Public transit with frequency-based assignment
- 🚇 **Metro** - Rail transit with high capacity

### Core Capabilities

#### Network Modeling
- Nodes (intersections, stations, centroids)
- Links (roads, paths, transit lines)
- Traffic Analysis Zones (TAZ)
- Transit routes with schedules

#### Demand Modeling
- Trip generation (regression-based)
- Trip distribution (Gravity model with IPF balancing)
- OD matrix management
- Time period factoring

#### Mode Choice
- Multinomial logit model
- Generalized cost calculation
- Alternative-specific constants
- Elasticity analysis

#### Traffic Assignment
- All-or-Nothing (AON)
- User Equilibrium (Frank-Wolfe algorithm)
- System Optimal
- Stochastic User Equilibrium
- Transit assignment (frequency-based)

#### Performance Metrics
- VHT/VKT calculations
- Level of Service (LOS)
- Congestion indices
- Emissions estimation
- Fuel consumption

## Installation

```bash
# Requirements
pip install numpy pandas networkx matplotlib scipy

# Clone or copy the transport_model directory to your project
```

## Quick Start

```python
from transport_model import TransportSimulator

# Create simulator with sample network
sim = TransportSimulator("My City")
sim.create_sample_network(size='medium')

# Run simulation
results = sim.run_simulation()

# Generate report
print(sim.report_results(format='markdown'))
```

## Advanced Usage

### Custom Network Creation

```python
from transport_model import TransportSimulator
from transport_model.network import NodeType, LinkType

sim = TransportSimulator("Custom Network")
sim.initialize_network()

# Add nodes
sim.add_node(1, x=0, y=0)
sim.add_node(2, x=5, y=0)
sim.add_node(101, x=2, y=-2, node_type=NodeType.CENTROID, zone_id=1)

# Add zones
sim.add_zone(1, name="Downtown", centroid_node_id=101, 
             population=5000, employment=8000)

# Add links
sim.add_link(1, 1, 2, length=5, free_flow_speed=50, 
             capacity=2000, num_lanes=2, link_type=LinkType.ARTERIAL)

# Add transit route
sim.add_transit_route(1, "Bus Line 1", 'bus', 
                      node_sequence=[1, 2], frequency=6.0)

# Setup and run
sim.setup_modes(['car', 'bus'])
sim.setup_demand()
sim.generate_od_matrix()
sim.run_assignment(method='user_equilibrium')
```

### Scenario Analysis

```python
scenarios = [
    {'name': 'Base Case', 'modes': ['auto', 'transit']},
    {'name': 'High Growth', 'demand_factor': 1.3},
    {'name': 'Capacity Expansion', 'capacity_changes': {1: 1.5, 2: 1.5}}
]

results = sim.run_simulation(scenarios=scenarios)
```

### Mode Choice Analysis

```python
from transport_model.modes import ModeChoiceModel, CarMode, BusMode, MetroMode

mcm = ModeChoiceModel()
mcm.add_mode(CarMode())
mcm.add_mode(BusMode())
mcm.add_mode(MetroMode())

travel_times = {'car': 25, 'bus': 35, 'metro': 20}
distances = {'car': 15, 'bus': 17, 'metro': 14}

shares = mcm.predict_mode_shares(travel_times, distances)
# Returns: {'car': 0.35, 'bus': 0.25, 'metro': 0.40}
```

## Module Structure

```
transport_model/
├── __init__.py       # Package initialization
├── network.py        # Network data structures
├── modes.py          # Transportation mode definitions
├── demand.py         # Demand modeling (OD matrices)
├── assignment.py     # Traffic/transit assignment
├── utils.py          # Utility functions & metrics
├── simulator.py      # Main simulator class
└── examples.py       # Usage examples
```

## Key Classes

| Class | Description |
|-------|-------------|
| `TransportSimulator` | Main simulation controller |
| `TransportNetwork` | Network container (nodes, links, zones) |
| `Node`, `Link`, `Zone` | Network elements |
| `CarMode`, `BusMode`, etc. | Mode-specific characteristics |
| `ModeChoiceModel` | Discrete choice model |
| `ODMatrix` | Origin-Destination demand matrix |
| `TrafficAssignment` | Route assignment algorithms |
| `TransitAssignment` | Transit route loading |
| `PerformanceMetrics` | KPI calculations |

## Volume-Delay Functions

The tool implements several standard VDFs:

- **BPR**: Bureau of Public Roads (default)
  - `t = t0 * (1 + 0.15 * (v/c)^4)`
- **Conical**: Better behavior near capacity
- **Akcelik**: For signalized intersections
- **Davidson**: Alternative formulation

## Assignment Methods

1. **All-or-Nothing**: Simplest, all flow on shortest path
2. **User Equilibrium**: Wardrop's first principle (Nash equilibrium)
3. **System Optimal**: Minimizes total system cost
4. **Stochastic UE**: Accounts for perception errors

## Output Formats

Reports available in:
- Text format
- Markdown
- JSON

## License

MIT License - See LICENSE file for details.

## References

This tool implements standard transportation planning methodologies from:
- Ortúzar & Willumsen, "Modelling Transport"
- Sheffi, "Urban Transportation Networks"
- FHWA Traffic Assignment Manual
- PTV Visum Documentation
- Cube Analyst Documentation
