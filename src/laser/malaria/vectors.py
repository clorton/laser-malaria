"""
Implement components related to mosquito vectors in malaria transmission models
"""

import numpy as np


class MosquitoLifecycle:
    """
    Component for mosquito lifecycle dynamics (egg → larva → pupa → adult)
    """

    def __init__(self, model):
        """
        Initialize mosquito lifecycle component

        Parameters:
        -----------
        model : Model
            The malaria model instance
        """
        self.model = model

        # Development durations (temperature-dependent, using defaults for 27°C)
        self.egg_duration = 2.0  # Days as eggs
        self.larval_duration = 8.0  # Days as larvae
        self.pupal_duration = 2.0  # Days as pupae

        # Adult parameters
        self.adult_lifespan = 20.0  # Average adult lifespan in days
        self.eggs_per_batch = 100  # Eggs laid per blood meal

        # Mortality rates
        self.egg_mortality = 0.1 / self.egg_duration  # Daily mortality
        self.larval_mortality = 0.2 / self.larval_duration  # Daily mortality
        self.pupal_mortality = 0.1 / self.pupal_duration  # Daily mortality
        self.adult_mortality = 1.0 / self.adult_lifespan  # Daily mortality

    def step(self, tick):
        """
        Execute one timestep of mosquito lifecycle

        Parameters:
        -----------
        tick : int
            Current simulation timestep
        """
        # Age mosquitoes
        self._age_mosquitoes()

        # Apply mortality
        self._apply_larval_mortality()
        self._apply_adult_mortality()

        # Development transitions
        self._develop_larvae()

        # Egg laying
        self._lay_eggs()

    def get_development_rate(self, temperature):
        """
        Calculate temperature-dependent development rate

        Parameters:
        -----------
        temperature : float
            Temperature in Celsius

        Returns:
        --------
        float
            Development rate multiplier
        """
        # Simplified temperature relationship
        # Optimal around 27°C, slower at lower/higher temps
        optimal_temp = 27.0
        if temperature < 16.0 or temperature > 35.0:
            return 0.1  # Very slow development
        else:
            # Bell curve around optimal
            deviation = abs(temperature - optimal_temp)
            rate = 1.0 - (deviation / 20.0)
            return max(0.1, rate)

    def _age_mosquitoes(self):
        """Age all mosquito life stages"""
        # Age larvae
        if len(self.model.mozzie_larvae) > 0:
            self.model.mozzie_larvae.age += self.model.params.timestep

        # Age adults
        if len(self.model.mozzie_adults) > 0:
            self.model.mozzie_adults.age += self.model.params.timestep

    def _apply_larval_mortality(self):
        """Apply mortality to larval stages"""
        larvae = self.model.mozzie_larvae
        n_larvae = len(larvae)

        if n_larvae == 0:
            return

        # Stage-specific mortality
        mortality_probs = np.zeros(n_larvae)

        # Eggs
        egg_mask = larvae.development_stage == 0
        mortality_probs[egg_mask] = self.egg_mortality * self.model.params.timestep

        # Larvae
        larva_mask = larvae.development_stage == 1
        mortality_probs[larva_mask] = self.larval_mortality * self.model.params.timestep

        # Pupae
        pupa_mask = larvae.development_stage == 2
        mortality_probs[pupa_mask] = self.pupal_mortality * self.model.params.timestep

        # Density-dependent mortality (carrying capacity)
        for node in range(self.model.params.n_nodes):
            node_mask = larvae.node_id == node
            node_larvae = np.sum(node_mask)
            if node_larvae > 0:
                capacity = self.model.nodes.mosquito_capacity[node]
                if node_larvae > capacity:
                    # Additional mortality when over capacity
                    excess_factor = node_larvae / capacity
                    mortality_probs[node_mask] *= excess_factor

        # Sample deaths
        random_draws = np.random.random(n_larvae)
        deaths = random_draws < mortality_probs

        # Remove dead larvae
        if np.any(deaths):
            larvae.remove(np.where(deaths)[0])

    def _apply_adult_mortality(self):
        """Apply mortality to adult mosquitoes"""
        adults = self.model.mozzie_adults
        n_adults = len(adults)

        if n_adults == 0:
            return

        # Base mortality rate
        mortality_prob = self.adult_mortality * self.model.params.timestep

        # Age-dependent mortality (older mosquitoes more likely to die)
        age_factor = adults.age / self.adult_lifespan
        mortality_probs = mortality_prob * (1.0 + age_factor)

        # Sample deaths
        random_draws = np.random.random(n_adults)
        deaths = random_draws < mortality_probs

        # Remove dead adults
        if np.any(deaths):
            adults.remove(np.where(deaths)[0])

    def _develop_larvae(self):
        """Progress larvae through development stages"""
        larvae = self.model.mozzie_larvae
        n_larvae = len(larvae)

        if n_larvae == 0:
            return

        # Get temperature-dependent development rates
        # Simplified: use first node temperature for all
        temperature = self.model.nodes.temperature[0]
        dev_rate = self.get_development_rate(temperature)

        # Eggs to larvae
        egg_mask = (larvae.development_stage == 0) & (larvae.age >= self.egg_duration * dev_rate)
        larvae.development_stage[egg_mask] = 1  # Become larvae

        # Larvae to pupae
        larva_mask = (larvae.development_stage == 1) & (larvae.age >= (self.egg_duration + self.larval_duration) * dev_rate)
        larvae.development_stage[larva_mask] = 2  # Become pupae

        # Pupae to adults (emergence)
        pupa_mask = (larvae.development_stage == 2) & (larvae.age >= (self.egg_duration + self.larval_duration + self.pupal_duration) * dev_rate)

        if np.any(pupa_mask):
            emerging_indices = np.where(pupa_mask)[0]
            n_emerging = len(emerging_indices)

            # Add new adults
            self.model.mozzie_adults.add(n_emerging)

            # Set properties of new adults
            new_indices = slice(-n_emerging, None)
            self.model.mozzie_adults.age[new_indices] = 0.0
            self.model.mozzie_adults.infection_status[new_indices] = 0  # Susceptible
            self.model.mozzie_adults.blood_meal_status[new_indices] = 0  # Hungry
            self.model.mozzie_adults.node_id[new_indices] = larvae.node_id[emerging_indices]

            # Set sex (roughly 50:50)
            self.model.mozzie_adults.sex[new_indices] = np.random.randint(0, 2, n_emerging)

            # Remove emerged pupae from larvae
            larvae.remove(emerging_indices)

    def _lay_eggs(self):
        """Female mosquitoes lay eggs after blood meal"""
        adults = self.model.mozzie_adults
        n_adults = len(adults)

        if n_adults == 0:
            return

        # Find females ready to lay (have completed gonotrophic cycle)
        ready_females = (adults.sex == 1) & (adults.blood_meal_status == 3)

        if np.any(ready_females):
            laying_indices = np.where(ready_females)[0]
            n_laying = len(laying_indices)

            # Calculate total eggs
            total_eggs = n_laying * self.eggs_per_batch

            # Add eggs to larvae LaserFrame
            self.model.mozzie_larvae.add(total_eggs)

            # Set properties of new eggs
            new_indices = slice(-total_eggs, None)
            self.model.mozzie_larvae.age[new_indices] = 0.0
            self.model.mozzie_larvae.development_stage[new_indices] = 0  # Egg stage

            # Eggs laid at same node as mother
            egg_nodes = np.repeat(adults.node_id[laying_indices], self.eggs_per_batch)
            self.model.mozzie_larvae.node_id[new_indices] = egg_nodes

            # Reset blood meal status for laying females
            adults.blood_meal_status[laying_indices] = 0  # Ready to feed again


class BloodFeeding:
    """
    Component for mosquito blood-feeding behavior
    """

    def __init__(self, model):
        """
        Initialize blood feeding component

        Parameters:
        -----------
        model : Model
            The malaria model instance
        """
        self.model = model

        # Feeding parameters
        self.gonotrophic_cycle = 3.0  # Days between blood meals
        self.human_biting_rate = 0.3  # Proportion attempting to bite per day
        self.feeding_success_rate = 0.8  # Proportion of attempts that succeed

    def step(self, tick):
        """
        Execute one timestep of blood feeding

        Parameters:
        -----------
        tick : int
            Current simulation timestep
        """
        # Progress gonotrophic cycle
        self._progress_gonotrophic_cycle()

        # Attempt blood feeding
        self._blood_feed()

    def _progress_gonotrophic_cycle(self):
        """Progress females through gonotrophic cycle"""
        adults = self.model.mozzie_adults

        # Only females have blood meal cycle
        females = adults.sex == 1

        if np.any(females):
            female_indices = np.where(females)[0]

            # Increment status for fed females (status > 0)
            fed_females = female_indices[adults.blood_meal_status[female_indices] > 0]
            if len(fed_females) > 0:
                adults.blood_meal_status[fed_females] += self.model.params.timestep

                # Cap at gonotrophic cycle length (ready to lay)
                adults.blood_meal_status[fed_females] = np.minimum(
                    adults.blood_meal_status[fed_females],
                    self.gonotrophic_cycle
                )

    def _blood_feed(self):
        """Female mosquitoes attempt to take blood meals"""
        adults = self.model.mozzie_adults
        people = self.model.people

        # Find hungry females
        hungry_females = (adults.sex == 1) & (adults.blood_meal_status == 0)

        if not np.any(hungry_females):
            return

        hungry_indices = np.where(hungry_females)[0]
        n_hungry = len(hungry_indices)

        # Determine how many attempt to feed this timestep
        feeding_prob = self.human_biting_rate * self.model.params.timestep
        random_draws = np.random.random(n_hungry)
        attempting = random_draws < feeding_prob

        if not np.any(attempting):
            return

        attempting_indices = hungry_indices[attempting]

        # Check host availability by node
        for node in range(self.model.params.n_nodes):
            # Mosquitoes in this node
            node_mosquitoes = attempting_indices[adults.node_id[attempting_indices] == node]
            n_attempting = len(node_mosquitoes)

            if n_attempting == 0:
                continue

            # Humans in this node
            node_humans = np.sum(people.node_id == node)

            if node_humans == 0:
                continue  # No hosts available

            # Calculate successful feeds (limited by host availability)
            max_bites = min(n_attempting, node_humans * 2)  # Each human can be bitten multiple times
            expected_success = min(max_bites, n_attempting * self.feeding_success_rate)
            n_success = np.random.poisson(expected_success)

            if n_success > 0:
                # Randomly select which mosquitoes successfully feed
                success_indices = np.random.choice(node_mosquitoes, size=min(n_success, len(node_mosquitoes)), replace=False)

                # Update blood meal status
                adults.blood_meal_status[success_indices] = 0.1  # Just fed

    def get_egg_laying_females(self):
        """
        Get indices of females ready to lay eggs

        Returns:
        --------
        ndarray
            Indices of females that have completed gonotrophic cycle
        """
        adults = self.model.mozzie_adults
        ready = (adults.sex == 1) & (adults.blood_meal_status >= self.gonotrophic_cycle)
        return np.where(ready)[0]
