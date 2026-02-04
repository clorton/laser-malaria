"""
Implement the main malaria model integrating humans, vectors, and interventions

This model class will have more LaserFrames than a basic S[E]I[R][S] model:

- people: LaserFrame for human hosts
- nodes: LaserFrame for geographic locations
- mosquitoes-adult: LaserFrame for mosquito vectors
- mosquitoes-larvae: LaserFrame for mosquito larvae
"""

import numpy as np
import laser.core as lc
from laser.core import PropertySet


class Model:
    """
    Malaria transmission model with human and mosquito populations

    This is a standalone model that doesn't inherit from laser.generic.Model
    to avoid complex initialization requirements.
    """

    def __init__(self, **kwargs):
        """
        Initialize the malaria model with human and mosquito populations

        Parameters:
        -----------
        n_agents : int
            Number of human agents (default: 1000)
        n_nodes : int
            Number of geographic nodes (default: 1)
        initial_mosquitoes : int
            Initial adult mosquito population (default: 5000)
        timestep : float
            Simulation timestep in days (default: 1.0)
        """
        # Set default parameters
        default_params = {
            'n_agents': 1000,
            'n_nodes': 1,
            'initial_mosquitoes': 5000,
            'timestep': 1.0,  # days
            'initial_larvae': 10000,
            'nticks': 365,  # Default simulation duration
        }

        # Merge with user-provided parameters
        params = {**default_params, **kwargs}

        # Store parameters as PropertySet for dot notation access
        self.params = PropertySet(params)

        # Create LaserFrames for people and nodes
        # LaserFrame initialization seems to add elements equal to capacity
        # So we just create with the desired number
        self.people = lc.LaserFrame(capacity=self.params.n_agents)

        self.nodes = lc.LaserFrame(capacity=self.params.n_nodes)

        # Initialize mosquito LaserFrames
        self._initialize_mosquito_laserframes()

        # Initialize human properties
        self._initialize_human_properties()

        # Initialize node properties
        self._initialize_node_properties()

        # Initialize components list if not already present
        if not hasattr(self, 'components'):
            self.components = []

        # Initialize tick counter
        self.tick = 0

    def _initialize_mosquito_laserframes(self):
        """Create and initialize mosquito LaserFrames"""

        # Adult mosquito LaserFrame
        self.mozzie_adults = lc.LaserFrame(capacity=self.params.initial_mosquitoes)

        # Adult mosquito properties
        self.mozzie_adults.age = np.random.uniform(0, 15, self.params.initial_mosquitoes)  # Age in days
        self.mozzie_adults.infection_status = np.zeros(self.params.initial_mosquitoes, dtype=int)  # 0=S, 1=E, 2=I
        self.mozzie_adults.blood_meal_status = np.random.randint(0, 4, self.params.initial_mosquitoes)  # Days since/until blood meal
        self.mozzie_adults.node_id = np.zeros(self.params.initial_mosquitoes, dtype=int)  # Location
        self.mozzie_adults.sex = np.random.randint(0, 2, self.params.initial_mosquitoes)  # 0=male, 1=female

        # Larval mosquito LaserFrame
        self.mozzie_larvae = lc.LaserFrame(capacity=self.params.initial_larvae)

        # Larval properties
        self.mozzie_larvae.age = np.random.uniform(0, 10, self.params.initial_larvae)  # Age in days
        self.mozzie_larvae.node_id = np.zeros(self.params.initial_larvae, dtype=int)  # Location
        self.mozzie_larvae.development_stage = np.zeros(self.params.initial_larvae, dtype=int)  # 0=egg, 1=larva, 2=pupa

    def _initialize_human_properties(self):
        """Initialize properties for human agents"""
        n_agents = len(self.people)

        # Age distribution (exponential for simple demographics)
        self.people.age = np.random.exponential(20, n_agents)  # Average age ~20 years
        self.people.age = np.clip(self.people.age, 0, 80)  # Cap at 80 years

        # Disease status: 0=Susceptible, 1=Exposed, 2=Infected, 3=Recovered
        self.people.infection_status = np.zeros(n_agents, dtype=int)

        # Immunity level (0-1 scale)
        self.people.immunity_level = np.zeros(n_agents)

        # Current location (node)
        if self.params.n_nodes == 1:
            self.people.node_id = np.zeros(n_agents, dtype=int)
        else:
            # Distribute across nodes
            self.people.node_id = np.random.randint(0, self.params.n_nodes, n_agents)

        # ITN ownership for interventions
        self.people.has_itn = np.zeros(n_agents, dtype=bool)
        self.people.itn_age = np.zeros(n_agents)  # Age of ITN in days

    def _initialize_node_properties(self):
        """Initialize properties for geographic nodes"""
        n_nodes = len(self.nodes)

        # Human population per node
        self.nodes.population = np.zeros(n_nodes, dtype=int)
        for node in range(n_nodes):
            self.nodes.population[node] = np.sum(self.people.node_id == node)

        # Mosquito carrying capacity
        self.nodes.mosquito_capacity = np.full(n_nodes, 10000.0)  # Max mosquitoes per node

        # Temperature (affects mosquito dynamics)
        self.nodes.temperature = np.full(n_nodes, 27.0)  # Default 27°C, optimal for mosquitoes

        # ITN coverage for interventions
        self.nodes.itn_coverage = np.zeros(n_nodes)

    def step(self):
        """
        Execute one timestep of the simulation
        """
        # Run all components in order
        for component in self.components:
            if hasattr(component, 'step'):
                component.step(self.tick)

        # Increment time
        self.tick += 1

    def run(self, n_steps=365):
        """
        Run the simulation for a specified number of steps

        Parameters:
        -----------
        n_steps : int
            Number of timesteps to run (default: 365 days)
        """
        for _ in range(n_steps):
            self.step()
