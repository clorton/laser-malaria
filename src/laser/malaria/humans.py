"""
Implement components related to human hosts in malaria transmission models
"""

import numpy as np


class Demographics:
    """
    Component for human vital dynamics (births and deaths)
    """

    def __init__(self, model):
        """
        Initialize demographics component

        Parameters:
        -----------
        model : Model
            The malaria model instance
        """
        self.model = model

        # Birth rate (births per 1000 per year, converted to daily)
        self.birth_rate = 30.0 / 1000.0 / 365.0

        # Age-specific death rates (simplified)
        # Could be replaced with KaplanMeierEstimator for more realistic mortality
        self.death_rates = {
            'infant': 50.0 / 1000.0 / 365.0,  # 0-1 year
            'child': 10.0 / 1000.0 / 365.0,   # 1-5 years
            'adult': 5.0 / 1000.0 / 365.0,    # 5-60 years
            'elderly': 40.0 / 1000.0 / 365.0  # 60+ years
        }

    def step(self, tick):
        """
        Execute one timestep of demographics

        Parameters:
        -----------
        tick : int
            Current simulation timestep
        """
        # Age progression
        self._age_people()

        # Deaths
        self._apply_mortality()

        # Births
        self._create_births()

    def _age_people(self):
        """Increment ages of all people"""
        # Age increases by timestep (converted to years)
        self.model.people.age += self.model.params.timestep / 365.0

    def _apply_mortality(self):
        """Apply age-specific mortality"""
        people = self.model.people
        n_people = len(people)

        if n_people == 0:
            return

        # Calculate death probabilities based on age
        death_probs = np.zeros(n_people)

        # Infants (0-1 year)
        infant_mask = people.age < 1.0
        death_probs[infant_mask] = self.death_rates['infant']

        # Children (1-5 years)
        child_mask = (people.age >= 1.0) & (people.age < 5.0)
        death_probs[child_mask] = self.death_rates['child']

        # Adults (5-60 years)
        adult_mask = (people.age >= 5.0) & (people.age < 60.0)
        death_probs[adult_mask] = self.death_rates['adult']

        # Elderly (60+ years)
        elderly_mask = people.age >= 60.0
        death_probs[elderly_mask] = self.death_rates['elderly']

        # Sample deaths
        random_draws = np.random.random(n_people)
        deaths = random_draws < death_probs

        # Remove dead people
        if np.any(deaths):
            people.remove(np.where(deaths)[0])

    def _create_births(self):
        """Create new births in the population"""
        people = self.model.people
        n_people = len(people)

        if n_people == 0:
            return

        # Calculate expected births
        # Only women of reproductive age (15-45) give birth
        reproductive_mask = (people.age >= 15.0) & (people.age <= 45.0)
        n_reproductive = np.sum(reproductive_mask)

        # Assume 50% are female
        n_reproductive_females = n_reproductive // 2

        # Expected births this timestep
        expected_births = n_reproductive_females * self.birth_rate

        # Sample actual births (Poisson distribution)
        n_births = np.random.poisson(expected_births)

        if n_births > 0:
            # Add newborns
            people.add(n_births)

            # Set newborn properties
            new_indices = slice(-n_births, None)
            people.age[new_indices] = 0.0
            people.infection_status[new_indices] = 0  # Susceptible
            people.immunity_level[new_indices] = 0.1  # Some maternal immunity

            # Inherit location from mothers (simplified - random node for now)
            if self.model.params.n_nodes == 1:
                people.node_id[new_indices] = 0
            else:
                people.node_id[new_indices] = np.random.randint(0, self.model.params.n_nodes, n_births)

            # No ITN by default
            people.has_itn[new_indices] = False
            people.itn_age[new_indices] = 0.0


class HumanInfection:
    """
    Component for human infection dynamics (SEIR model)
    """

    # Infection state constants
    SUSCEPTIBLE = 0
    EXPOSED = 1
    INFECTED = 2
    RECOVERED = 3

    def __init__(self, model):
        """
        Initialize human infection component

        Parameters:
        -----------
        model : Model
            The malaria model instance
        """
        self.model = model

        # Disease progression parameters
        self.incubation_period = 12.0  # Days from exposed to infected
        self.infectious_period = 200.0  # Days infectious (long for malaria)
        self.immunity_duration = 365.0  # Days of partial immunity after recovery

        # Progression rates (inverse of periods)
        self.incubation_rate = 1.0 / self.incubation_period
        self.recovery_rate = 1.0 / self.infectious_period
        self.immunity_waning_rate = 1.0 / self.immunity_duration

    def step(self, tick):
        """
        Execute one timestep of infection dynamics

        Parameters:
        -----------
        tick : int
            Current simulation timestep
        """
        # Progress exposed to infected
        self._progress_exposed()

        # Progress infected to recovered
        self._progress_infected()

        # Wane immunity
        self._wane_immunity()

        # Return recovered to susceptible if immunity is gone
        self._return_to_susceptible()

    def _progress_exposed(self):
        """Progress exposed individuals to infected state"""
        people = self.model.people
        exposed_mask = people.infection_status == self.EXPOSED

        if np.any(exposed_mask):
            # Probability of progressing this timestep
            progression_prob = self.incubation_rate * self.model.params.timestep

            # Sample progressions
            exposed_indices = np.where(exposed_mask)[0]
            random_draws = np.random.random(len(exposed_indices))
            progress_mask = random_draws < progression_prob

            # Update status
            progressing_indices = exposed_indices[progress_mask]
            people.infection_status[progressing_indices] = self.INFECTED

    def _progress_infected(self):
        """Progress infected individuals to recovered state"""
        people = self.model.people
        infected_mask = people.infection_status == self.INFECTED

        if np.any(infected_mask):
            # Probability of recovering this timestep
            recovery_prob = self.recovery_rate * self.model.params.timestep

            # Sample recoveries
            infected_indices = np.where(infected_mask)[0]
            random_draws = np.random.random(len(infected_indices))
            recover_mask = random_draws < recovery_prob

            # Update status
            recovering_indices = infected_indices[recover_mask]
            people.infection_status[recovering_indices] = self.RECOVERED

            # Grant immunity
            people.immunity_level[recovering_indices] = 1.0

    def _wane_immunity(self):
        """Decrease immunity levels over time"""
        people = self.model.people

        # All people with immunity lose some each timestep
        has_immunity = people.immunity_level > 0

        if np.any(has_immunity):
            # Decrease immunity
            immunity_decrease = self.immunity_waning_rate * self.model.params.timestep
            people.immunity_level[has_immunity] -= immunity_decrease

            # Ensure non-negative
            people.immunity_level = np.maximum(people.immunity_level, 0.0)

    def _return_to_susceptible(self):
        """Return recovered individuals to susceptible if immunity is lost"""
        people = self.model.people

        # Find recovered with no immunity
        can_reinfect = (people.infection_status == self.RECOVERED) & (people.immunity_level == 0.0)

        if np.any(can_reinfect):
            people.infection_status[can_reinfect] = self.SUSCEPTIBLE
