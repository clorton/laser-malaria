"""
Malaria transmission components for vector-to-human and human-to-vector transmission
"""

import numpy as np


class VectorToHuman:
    """
    Component for mosquito-to-human malaria transmission
    """

    def __init__(self, model):
        """
        Initialize vector-to-human transmission component

        Parameters:
        -----------
        model : Model
            The malaria model instance
        """
        self.model = model

        # Transmission parameters
        self.transmission_efficiency = 0.1  # Probability of transmission per infectious bite
        self.sporozoite_rate = 0.5  # Proportion of infectious mosquitoes with sporozoites

    def step(self, tick):
        """
        Execute one timestep of vector-to-human transmission

        Parameters:
        -----------
        tick : int
            Current simulation timestep
        """
        # Calculate transmission for each node
        for node in range(self.model.params.n_nodes):
            self._transmit_in_node(node)

    def calculate_eir(self, node_id):
        """
        Calculate Entomological Inoculation Rate (infectious bites per person per day)

        Parameters:
        -----------
        node_id : int
            The node to calculate EIR for

        Returns:
        --------
        float
            EIR value
        """
        adults = self.model.mozzie_adults
        people = self.model.people

        # Count infectious female mosquitoes in node
        infectious_females = (
            (adults.sex == 1) &
            (adults.infection_status == 2) &
            (adults.node_id == node_id)
        )
        n_infectious = np.sum(infectious_females)

        # Count people in node
        n_people = np.sum(people.node_id == node_id)

        if n_people == 0:
            return 0.0

        # Assume each infectious mosquito bites at a certain rate
        biting_rate = 0.3  # Bites per mosquito per day

        # Calculate EIR
        eir = (n_infectious * biting_rate * self.sporozoite_rate) / n_people

        return eir

    def _transmit_in_node(self, node_id):
        """
        Process transmission within a single node

        Parameters:
        -----------
        node_id : int
            The node to process transmission in
        """
        people = self.model.people
        adults = self.model.mozzie_adults

        # Find susceptible and exposed people in node
        susceptible_mask = (
            (people.infection_status == 0) &
            (people.node_id == node_id)
        )
        susceptible_indices = np.where(susceptible_mask)[0]

        if len(susceptible_indices) == 0:
            return

        # Find infectious female mosquitoes in node
        infectious_mosquito_mask = (
            (adults.sex == 1) &
            (adults.infection_status == 2) &
            (adults.node_id == node_id) &
            (adults.blood_meal_status < 0.5)  # Recently fed or attempting to feed
        )
        n_infectious_mosquitoes = np.sum(infectious_mosquito_mask)

        if n_infectious_mosquitoes == 0:
            return

        # Calculate force of infection
        n_people = len(susceptible_indices)
        eir = self.calculate_eir(node_id)

        # Probability of infection per person this timestep
        # Account for immunity reducing infection probability
        base_infection_prob = 1.0 - np.exp(-eir * self.model.params.timestep * self.transmission_efficiency)

        # Apply transmission to each susceptible person
        for person_idx in susceptible_indices:
            # Reduce probability based on immunity
            immunity = people.immunity_level[person_idx]
            infection_prob = base_infection_prob * (1.0 - immunity)

            # Sample infection
            if np.random.random() < infection_prob:
                people.infection_status[person_idx] = 1  # Become exposed


class HumanToVector:
    """
    Component for human-to-mosquito malaria transmission
    """

    def __init__(self, model):
        """
        Initialize human-to-vector transmission component

        Parameters:
        -----------
        model : Model
            The malaria model instance
        """
        self.model = model

        # Transmission parameters
        self.gametocyte_efficiency = 0.05  # Base probability of transmission per blood meal
        self.extrinsic_incubation_period = 10.0  # Days for parasite development in mosquito

    def step(self, tick):
        """
        Execute one timestep of human-to-vector transmission

        Parameters:
        -----------
        tick : int
            Current simulation timestep
        """
        # Progress exposed mosquitoes
        self._progress_exposed_mosquitoes()

        # New infections during blood feeding
        self._infect_feeding_mosquitoes()

    def calculate_infectivity(self, human_infection_status):
        """
        Calculate infectivity of humans based on infection status

        Parameters:
        -----------
        human_infection_status : int
            Infection status of human

        Returns:
        --------
        float
            Probability of infecting a mosquito
        """
        if human_infection_status == 2:  # Infected
            return self.gametocyte_efficiency * 2.0  # Higher during acute infection
        elif human_infection_status == 3:  # Recovered
            return self.gametocyte_efficiency * 0.5  # Lower but still possible
        else:
            return 0.0

    def _progress_exposed_mosquitoes(self):
        """Progress exposed mosquitoes through extrinsic incubation period"""
        adults = self.model.mozzie_adults

        exposed_mask = adults.infection_status == 1

        if np.any(exposed_mask):
            # Simple progression: fixed probability based on incubation period
            progression_prob = (1.0 / self.extrinsic_incubation_period) * self.model.params.timestep

            exposed_indices = np.where(exposed_mask)[0]
            random_draws = np.random.random(len(exposed_indices))
            progress_mask = random_draws < progression_prob

            # Update to infectious
            progressing_indices = exposed_indices[progress_mask]
            adults.infection_status[progressing_indices] = 2

    def _infect_feeding_mosquitoes(self):
        """Infect susceptible mosquitoes taking blood meals from infectious humans"""
        adults = self.model.mozzie_adults
        people = self.model.people

        # Find susceptible female mosquitoes that just fed
        feeding_females = (
            (adults.sex == 1) &
            (adults.infection_status == 0) &
            (adults.blood_meal_status > 0) &
            (adults.blood_meal_status < 1.0)  # Recently fed
        )

        if not np.any(feeding_females):
            return

        feeding_indices = np.where(feeding_females)[0]

        # Process by node
        for node in range(self.model.params.n_nodes):
            # Mosquitoes in this node
            node_mosquito_mask = adults.node_id[feeding_indices] == node
            node_mosquitoes = feeding_indices[node_mosquito_mask]

            if len(node_mosquitoes) == 0:
                continue

            # Infectious humans in this node
            infectious_humans = (
                ((people.infection_status == 2) | (people.infection_status == 3)) &
                (people.node_id == node)
            )
            n_infectious_humans = np.sum(infectious_humans)

            if n_infectious_humans == 0:
                continue

            # Proportion of humans that are infectious
            n_humans_in_node = np.sum(people.node_id == node)
            if n_humans_in_node == 0:
                continue

            infectious_proportion = n_infectious_humans / n_humans_in_node

            # For each feeding mosquito, probability of feeding on infectious human
            for mosquito_idx in node_mosquitoes:
                if np.random.random() < infectious_proportion:
                    # Fed on infectious human, check if mosquito gets infected
                    # Get average infectivity (simplified)
                    avg_infectivity = self.gametocyte_efficiency

                    if np.random.random() < avg_infectivity:
                        adults.infection_status[mosquito_idx] = 1  # Become exposed