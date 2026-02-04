# LASER Framework API Summary

## Overview

LASER (Light Agent Spatial modeling for ERadication) is a high-performance, stochastic agent-based simulation framework for modeling the spread of infectious diseases. It emphasizes spatial structure, age demographics, and modular disease logic through Python components.

## Architecture

The framework represents systems as mutable dataframes where:
- Each column corresponds to a numerical property (e.g., `node_id`, `age`, `infection_status`, `infectious_timer`)
- Each row represents an individual agent
- Components process properties and run at each timestep to update the dataframe
- Can be implemented in NumPy (default), Numba, or C with optimizations

## laser-core Module

### LaserFrame Class

Core dataframe class similar to Pandas DataFrame that manages agent and node data.

**Key Methods:**

- `add_scalar_property(name: str, dtype=np.uint32, default=0)` - Add scalar property to agents
- `add_vector_property(name: str, length: int, dtype=np.uint32, default=0)` - Add vector property with specified length
- `add(count: int) -> tuple[int, int]` - Add new agents, returns (start_index, end_index)
- `count` - Property returning current count (equivalent to `len()`)
- `capacity` - Property returning total capacity for dynamic properties
- `save_snapshot()` - Save LaserFrame to HDF5 file
- `load_snapshot()` - Load LaserFrame from HDF5 file
- `sort()` - Sort numpy arrays based on provided indices
- `squash()` - Compress dataframe by removing inactive agents

### Demographics Module (`laser_core.demographics`)

**pyramid module:**
- Supports initialization of agents with plausible initial ages
- `AliasedDistribution` class - Generate samples using Vose alias method

**Population distribution functions:**
- `distribute_population_tapered()` - Distribute population across nodes with tapering
- `distribute_population_skewed()` - Calculate population distribution with rural/urban split

### Migration Module (`laser_core.migration`)

Provides various migration network models:

- `gravity()` - Gravity model for migration based on population and distance
- `competing_destinations()` - Gravity model adjusted for destination competition
- `stouffer()` - Stouffer's intervening opportunities model
- `radiation()` - Radiation model for human mobility
- `distance()` - Calculate great-circle distance using Haversine formula

### Utility Classes

- **SortedQueue** - High-performance priority queue for scheduled events
- **PropertySet** - Smart dictionary with dot-notation access to keys

## laser-generic Module

Built on top of laser-core, provides epidemiological modeling tools.

### Pre-built Disease Models

- SI (Susceptible-Infected)
- SIS (Susceptible-Infected-Susceptible)
- SIR (Susceptible-Infected-Recovered)
- SIRS (Susceptible-Infected-Recovered-Susceptible)
- SEIR (Susceptible-Exposed-Infected-Recovered)
- SEIRS (Susceptible-Exposed-Infected-Recovered-Susceptible)

### Key Feature Modules

1. **Disease Transmission** - Models infection dynamics between agents
2. **Vital Dynamics** - Components for births and mortality modeling
3. **Immunization** - Routine immunization tracking and campaigns
4. **Importation** - Disease case importation mechanisms
5. **Distributions** - Numba-compatible probability distributions

## Model Structure

The `Model` object is the central data structure encapsulating:
- **Agent Population** - Represented as a LaserFrame
- **Node Information** - Spatial/geographic data
- **Components** - Modular behavior units with:
  - Initialization function
  - Step function (runs each timestep)

## Performance Optimizations

Key design principles for efficiency:
- **Preallocated Memory** - All arrays allocated at initialization
- **Sequential Array Access** - Process data sequentially to optimize CPU cache
- **No Runtime Allocation** - Eliminates dynamic memory allocation during simulation
- **SIMD/OpenMP Support** - Can leverage parallel processing optimizations

## Installation

```bash
uv pip install laser-generic
```

## Usage Pattern

1. Create LaserFrame for agents and nodes
2. Add properties (scalar/vector) for model state
3. Define components with init and step functions
4. Compose components into complete model
5. Run simulation by calling step functions each timestep

## File I/O

- No required input file format - flexible data loading
- HDF5 preferred for large output files
- User responsible for collecting and writing output data