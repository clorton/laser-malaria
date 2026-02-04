"""
Malaria intervention components
"""

import numpy as np


class ITN:
    """
    Insecticide-Treated Net (ITN) intervention component
    """

    def __init__(self, model):
        """
        Initialize ITN intervention

        Parameters:
        -----------
        model : Model
            The malaria model instance
        """
        self.model = model

        # ITN parameters
        self.coverage = 0.0  # Initial coverage (0-1)
        self.efficacy = 0.5  # Reduction in biting rate when protected
        self.killing_effect = 0.2  # Probability of killing mosquito on contact
        self.repelling_effect = 0.3  # Probability of repelling mosquito
        self.decay_rate = 1.0 / (3.0 * 365.0)  # Efficacy decays over 3 years

    def step(self, tick):
        """
        Execute one timestep of ITN effects

        Parameters:
        -----------
        tick : int
            Current simulation timestep
        """
        # Age ITNs
        self._age_itns()

        # Apply protective effects during mosquito feeding
        self._apply_protective_effects()

        # Apply mosquito killing effects
        self._apply_killing_effects()

    def distribute_nets(self, coverage=None):
        """
        Distribute ITNs to population

        Parameters:
        -----------
        coverage : float, optional
            Target coverage level (0-1)
        """
        if coverage is not None:
            self.coverage = coverage

        people = self.model.people
        n_people = len(people)

        # Randomly select people to receive ITNs
        n_with_nets = int(n_people * self.coverage)
        selected_indices = np.random.choice(n_people, size=n_with_nets, replace=False)

        # Reset all ITN ownership
        people.has_itn[:] = False
        people.itn_age[:] = 0.0

        # Give ITNs to selected people
        people.has_itn[selected_indices] = True
        people.itn_age[selected_indices] = 0.0

    def distribute_nets_by_node(self):
        """
        Distribute ITNs according to node-specific coverage levels
        """
        people = self.model.people
        nodes = self.model.nodes

        # Reset all ITN ownership
        people.has_itn[:] = False
        people.itn_age[:] = 0.0

        # Distribute by node
        for node_id in range(self.model.params.n_nodes):
            node_coverage = nodes.itn_coverage[node_id]

            # Find people in this node
            node_mask = people.node_id == node_id
            node_indices = np.where(node_mask)[0]
            n_node_people = len(node_indices)

            if n_node_people > 0 and node_coverage > 0:
                # Select people to receive ITNs
                n_with_nets = int(n_node_people * node_coverage)
                selected = np.random.choice(node_indices, size=n_with_nets, replace=False)

                # Give ITNs
                people.has_itn[selected] = True
                people.itn_age[selected] = 0.0

    def calculate_protected_biting_rate(self, baseline_rate):
        """
        Calculate reduced biting rate for ITN-protected individuals

        Parameters:
        -----------
        baseline_rate : float
            Baseline biting rate without protection

        Returns:
        --------
        float
            Protected biting rate
        """
        return baseline_rate * (1.0 - self.efficacy)

    def calculate_efficacy_with_decay(self, itn_age):
        """
        Calculate ITN efficacy accounting for decay over time

        Parameters:
        -----------
        itn_age : float
            Age of ITN in days

        Returns:
        --------
        float
            Current efficacy (0-1)
        """
        # Exponential decay
        decay_factor = np.exp(-self.decay_rate * itn_age)
        return self.efficacy * decay_factor

    def _age_itns(self):
        """Age all ITNs by one timestep"""
        people = self.model.people
        has_itn = people.has_itn

        if np.any(has_itn):
            people.itn_age[has_itn] += self.model.params.timestep

    def _apply_protective_effects(self):
        """Reduce mosquito biting on protected individuals"""
        people = self.model.people

        # This is a simplified model - in reality would integrate with blood feeding
        # For now, we'll reduce the infection probability for protected people

        # Find people with ITNs
        protected = people.has_itn

        if np.any(protected):
            protected_indices = np.where(protected)[0]

            # Calculate average efficacy based on ITN age
            for idx in protected_indices:
                itn_age = people.itn_age[idx]
                current_efficacy = self.calculate_efficacy_with_decay(itn_age)

                # Boost immunity temporarily (simplified protection model)
                # This represents reduced exposure
                immunity_boost = current_efficacy * 0.5
                people.immunity_level[idx] = min(1.0, people.immunity_level[idx] + immunity_boost)

    def _apply_killing_effects(self):
        """Kill mosquitoes that contact ITNs"""
        adults = self.model.mozzie_adults
        people = self.model.people

        # Find female mosquitoes attempting to feed
        feeding_females = (
            (adults.sex == 1) &
            (adults.blood_meal_status < 0.5)  # Recently attempting to feed
        )

        if not np.any(feeding_females):
            return

        feeding_indices = np.where(feeding_females)[0]

        # Process by node
        deaths = []
        for node in range(self.model.params.n_nodes):
            # Mosquitoes in this node
            node_mosquitoes = feeding_indices[adults.node_id[feeding_indices] == node]

            if len(node_mosquitoes) == 0:
                continue

            # Proportion of people with ITNs in this node
            node_people = people.node_id == node
            if not np.any(node_people):
                continue

            itn_coverage = np.mean(people.has_itn[node_people])

            # For each mosquito, probability of contacting ITN
            for mosquito_idx in node_mosquitoes:
                if np.random.random() < itn_coverage:
                    # Contacted ITN, check if killed
                    if np.random.random() < self.killing_effect:
                        deaths.append(mosquito_idx)

        # Remove killed mosquitoes
        if deaths:
            adults.remove(np.array(deaths))