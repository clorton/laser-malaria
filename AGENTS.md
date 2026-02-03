# laser-core
```import laser.core as lc```

class KaplanMeierEstimator
Sample remaining time from a survival curve.
KaplanMeierEstimator(source: Uniont[np.ndarray, list, Path, str]) - load cumulative deaths from array, list, or file.
cumulative_deaths() - return underlying distribution data
sample(current: np.ndarray, max_index: int) - for each entry in current, return a sample >= that value based on the survival curve
predict_year_of_death(ages_years: np.ndarray, max_year) - for each entry in ages_years, return a sample year >= that value based on the survival curve
predict_age_at_death(ages_days: np.ndarray, max_year) - for each entry in ages_days, return a sample day of death >= that value based on the survival curve

class AliasedDistribution
Sample from an arbitrary distribution using the Vose alias method.
AliasedDistribution(counts) - initialize the sampler with the given counts by index
alias() - return the underlying alias data
probs() - return the underlying probability data
total() - return the total of counts
load_pyramid_csv(file: Path) - load a CSV file with population pyramid data and return it as a NumPy array

## Distributions
Numba compatible functions drawing from given statistical distributions.
beta(a, b) - draw from a parameterized beta distribution
binomial(n, p) - draw from a parameterized binomial distribution
constant_float(value) - return a constant floating point value
constant_int(value) - return a constant integer value
exponential(scale) - draw from a parameterized exponential distribution
gamma(shape, scale) - draw from a parameterized gamma distribution
logistic(loc, scale) - draw from a parameterized logistic distribution
lognormal(mean, sigma) - draw from a parameterized lognormal distribution
negative_binomial(n, p) - draw from a parameterized negative_binomial distribution
normal(loc, scale) - draw from a parameterized normal distribution
poisson(lam) - draw from a parameterized poisson distribution
uniform(low, high) - draw from a parameterized uniform distribution
weibull(a, lam) - draw from a parameterized weibull distribution

## LaserFrame
This is the fundamental data structure of LASER models. It allows for dynamic addition of properties for the elements in the LaserFrame, keeping the data in a struct of array rather than an array of structs which optimized data access patterns for modern CPUs.
LaserFrame(capacity: int, initial_count: int) - initialized the LaserFrame with a fixed total capacity and set the initial count of elements.
add_scalar_property(name: str, dtype: np.dtype, default) - add a property with the given name, datatype, and default value with one value per element in the LaserFrame
add_vector_property(name: str, length: int, dtype: np.dtype, default) - add a property with the given name, datatype, and default value with length values per element in the LaserFrame. This is commonly used to add a time dimension to data.
add_array_property(name: str, shape: tuple, dtype: np.dtype, default) - add a property with the given name, datatype, and default value with shape values to LaserFrame. There is no implied number of elements dimension to this property. It is commonly used to add two dimensional - space and time - data to a LaserFrame representing geographic nodes or patches. For example - a seasonality factor which varies both spacially and temporally.
count() - return the current count of active elements in the LaserFrame. 0 <= count <= capacity
capacity() - return the maximum capacity of the LaserFrame
add(count: int) - increase the current count of active elements in the LaserFrame and return the start and end indices of the new elements
describe(target: str) - return a string describing the properties of the LaserFrame. Use target as a header for this string.

## Migration
These functions use the distances between geographic nodes and their populations to generate a matrix of connectivity values between each geographic node.
gravity(pops: np.ndarray, distances: np.ndarray, k: float, a: float, b: float, c: float) - return a connectivity matrix based on the gravity model - network_{i,j} = k \cdot \frac{p_i^a \cdot p_j^b}{distance_{i,j}^c}
competing_destinations(pops: np.ndarray, distances: np.ndarray, k: float, a: float, b: float, c: float) - return a connectivity matrix based on the competing destinations model - network_{i,j} = k \times p_i^a \times p_j^b / distance_{i,j}^c \times \sum_k {(p_k^b / distance_{j,k}^c \text {\small for k not in [i,j]})^{delta} }
stouffer(pops: np.ndarray, distances: np.ndarray, k: float, a: float, b: float) - return a connectivity matrix based on a modified Stouffer's model - network_{i,j} = k \times p_i \times p_j / ( (p_i + \sum_k {p_k}) (p_i + p_j + \sum_k {p_k}) )
radiation(pops: np.ndarray, distances: np.ndarray, k: float, include_home: bool) - return a connectivity matrix based on the radiation model - network_{i,j} = k \times p_i^a \times (p_j / \sum_k {p_k} )^b
distance(lat1: np.ndarray, lon1: np.ndarray, lat2: np.ndarray = None, lon2: np.ndarray = None) - calculate the great-circle distance between two points on the Earth's surface. If lat2 and lon2 are None, calculate the distances between all pairs in lat1, lon1.
row_normalizer(network, max_rowsum) - normalizes the rows of a given network matrix so that no row sum exceeds the given value. This function is used to ensure that only a given fraction of a node's population can migrate in a certain timeframe.

## PropertySet
This class works like a Python dictionary with the syntactic sugar of allowing for "dot access" to fields, e.g. params.parameter rather than params["parameter"]. LASER models prefer to use PropertySet objects over using regular Python dictionaries.
PropertySet(bags: Union[PropertySet, list, tuple, dict]) - create a PropertySet from another PropertySet, list or tuple of key:value pairs, or a regular Python dictionary

## Random
This module provides a few functions for managing PRNG state for LASER models.
seed(seed) - initialize the NumPy and Numba pseudo-random number generators and create a global NumPy generator for use
get_seed() - return the seed value used in the seed() functions
prng() - get the pseudo-random number generator initialized by the seed() function, call the seed() function the first time if necessary

## Utils
This module provides a number of utility functions for LASER models.
calc_capacity(birthrates: np.ndarray, initial_pop: np.ndarray, safety_factor: float = 1.0) - returns the expected final population of each node based on the initial_pop of each node and the birthrates. Larger safety factors account for less statistically likely maximum populations.
grid(M: int, N: int, node_size_degs: float, population_fn, origin_x: float = 0, origin_y: float = 0, states: list = None) - creates a GeoPandas GeoDataFrame with an entry for each of MxN cells of size node_size_degs moving north and east from origin_x and origin_y. The population_fn, if provides, returns the population for each cell given the x and y indices.
initialize_population(grid: GeoPandasDataFrame, initial: Union[list, np.ndarray], states) - given a list of length number of grid cells and width/depth of number of states, sets the initial value of the states columns in the GeoDataFrame according to either the integer value of `initial` or the fractional value of grid.population from `initial`.

# laser-generic
```import laser.generic as lg```

## class Model
The Model class from laser.generic holds the parameters for the disease model, holds the list of components that implement the dynamics of the disease model, and has a `run()` function which calls each component in order for each time step of the simulation (`params.nticks`).
Model(scenario, params, birthrates=None, name: str) - initializes a model using the GeoDataFrame `scenario` and `birthrates` to determine the required capacity of the `people` LaserFrame - which tracks individual agent state - and uses the number of nodes (len(scenario)) to initialize the `nodes` LaserFrame - which tracks node level parameters and state.
run() - calls the `step()` function on each component of the model once for each time step, `tick`, in the simulation.
components - a writeable/readable property of LaserFrame. components must be set to the list of components implementing the disease model before calling `run()`.
visualize(pdf: bool = True) - calls `plot()` on all components which have a `plot()` function and draws the plots into a PDF file.

### components
Components are where the dynamics of a LASER model are implemented. Each component creates the necessary scalar, vector, or array properties on LaserFrames in the parent model object during initialization. Each component implements a `step(tick)` function which inspects and updates one of properties of the agents and/or nodes of the disease model. When possible, the regular Python function `step()` sets up and calls a Numba compiled "kernel" which operates on the agents of the model in parallel using `nb.prange()`. Ideally, each component also implements a `plot()` function which yields one or more plots giving insight into the functioning of the component, e.g., a vital dynamics or demographics component might plot the number of births, number of deaths, and total population over time.

