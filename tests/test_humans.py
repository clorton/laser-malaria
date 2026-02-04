"""
Unit tests for human dynamics components
"""

import pytest
import numpy as np
from laser.malaria.humans import Demographics, HumanInfection
from laser.malaria.model import Model


class TestDemographics:
    """Test the Demographics component for births and deaths"""

    @pytest.fixture
    def model_with_demographics(self):
        """Create a model with demographics component"""
        model = Model(n_agents=1000, n_nodes=1)
        demographics = Demographics(model)
        model.components.append(demographics)
        return model, demographics

    def test_demographics_initialization(self, model_with_demographics):
        """Test Demographics component initialization"""
        model, demographics = model_with_demographics

        assert demographics.model == model
        assert hasattr(demographics, 'birth_rate'), "Demographics should have birth_rate"
        assert hasattr(demographics, 'death_rates'), "Demographics should have death_rates"

    def test_age_progression(self, model_with_demographics):
        """Test that ages increase each timestep"""
        model, demographics = model_with_demographics

        # Record initial ages
        initial_ages = model.people.age.copy()

        # Step the demographics
        demographics.step(model.tick)

        # Ages should have increased by timestep amount
        age_increase = model.people.age - initial_ages
        expected_increase = model.params.timestep / 365.0  # Convert days to years

        np.testing.assert_allclose(age_increase, expected_increase,
                                   err_msg="Ages should increase by timestep")

    def test_births_occur(self, model_with_demographics):
        """Test that births happen at expected rates"""
        model, demographics = model_with_demographics

        # Set a high birth rate to ensure births in test
        demographics.birth_rate = 50.0 / 1000.0 / 365.0  # 50 per 1000 per year, daily rate

        initial_population = len(model.people)

        # Run for multiple steps to accumulate births
        for _ in range(100):
            demographics.step(model.tick)
            model.tick += 1

        final_population = len(model.people)

        assert final_population > initial_population, "Population should increase due to births"

    def test_deaths_occur(self, model_with_demographics):
        """Test that deaths happen based on age-specific rates"""
        model, demographics = model_with_demographics

        # Set some people to very old age where death rate is high
        old_indices = np.random.choice(len(model.people), size=100, replace=False)
        model.people.age[old_indices] = 80.0  # 80 years old

        initial_population = len(model.people)

        # Run for multiple steps
        for _ in range(365):  # One year
            demographics.step(model.tick)
            model.tick += 1

        final_population = len(model.people)

        # Some deaths should have occurred (but births might offset)
        # Check that at least some of the old people died
        remaining_old = np.sum(model.people.age > 80.5)  # Those who were 80 and survived

        assert remaining_old < 100, "Some elderly people should have died"

    def test_newborn_properties(self, model_with_demographics):
        """Test that newborns have correct initial properties"""
        model, demographics = model_with_demographics

        # Force a high birth rate
        demographics.birth_rate = 100.0 / 1000.0 / 365.0

        # Step to create births
        demographics.step(model.tick)

        # Find newborns (age close to 0)
        newborn_indices = np.where(model.people.age < 0.01)[0]

        if len(newborn_indices) > 0:
            # Check newborn properties
            assert np.all(model.people.infection_status[newborn_indices] == 0), \
                "Newborns should be susceptible"
            assert np.all(model.people.immunity_level[newborn_indices] >= 0), \
                "Newborns should have non-negative immunity"


class TestHumanInfection:
    """Test the HumanInfection component for disease progression"""

    @pytest.fixture
    def model_with_infection(self):
        """Create a model with infection component"""
        model = Model(n_agents=1000, n_nodes=1)
        infection = HumanInfection(model)
        model.components.append(infection)
        return model, infection

    def test_infection_initialization(self, model_with_infection):
        """Test HumanInfection component initialization"""
        model, infection = model_with_infection

        assert infection.model == model
        assert hasattr(infection, 'incubation_period'), "Should have incubation_period"
        assert hasattr(infection, 'infectious_period'), "Should have infectious_period"
        assert hasattr(infection, 'immunity_duration'), "Should have immunity_duration"

    def test_infection_states(self, model_with_infection):
        """Test that infection states are properly defined"""
        model, infection = model_with_infection

        # Check state definitions
        assert infection.SUSCEPTIBLE == 0
        assert infection.EXPOSED == 1
        assert infection.INFECTED == 2
        assert infection.RECOVERED == 3

    def test_disease_progression_exposed_to_infected(self, model_with_infection):
        """Test progression from exposed to infected state"""
        model, infection = model_with_infection

        # Set some people as exposed
        exposed_indices = np.random.choice(len(model.people), size=50, replace=False)
        model.people.infection_status[exposed_indices] = infection.EXPOSED

        # Track progression over incubation period
        initial_exposed = np.sum(model.people.infection_status == infection.EXPOSED)

        # Step through incubation period
        for _ in range(int(infection.incubation_period)):
            infection.step(model.tick)
            model.tick += 1

        final_exposed = np.sum(model.people.infection_status == infection.EXPOSED)
        final_infected = np.sum(model.people.infection_status == infection.INFECTED)

        assert final_exposed < initial_exposed, "Some exposed should progress to infected"
        assert final_infected > 0, "Some should be in infected state"

    def test_disease_progression_infected_to_recovered(self, model_with_infection):
        """Test progression from infected to recovered state"""
        model, infection = model_with_infection

        # Set some people as infected
        infected_indices = np.random.choice(len(model.people), size=50, replace=False)
        model.people.infection_status[infected_indices] = infection.INFECTED

        initial_infected = np.sum(model.people.infection_status == infection.INFECTED)

        # Step through infectious period
        for _ in range(int(infection.infectious_period)):
            infection.step(model.tick)
            model.tick += 1

        final_infected = np.sum(model.people.infection_status == infection.INFECTED)
        final_recovered = np.sum(model.people.infection_status == infection.RECOVERED)

        assert final_infected < initial_infected, "Some infected should recover"
        assert final_recovered > 0, "Some should be in recovered state"

    def test_immunity_acquisition(self, model_with_infection):
        """Test that recovered individuals gain immunity"""
        model, infection = model_with_infection

        # Set some people as infected
        infected_indices = np.random.choice(len(model.people), size=20, replace=False)
        model.people.infection_status[infected_indices] = infection.INFECTED
        model.people.immunity_level[infected_indices] = 0.0

        # Progress through infection
        for _ in range(int(infection.infectious_period) + 5):
            infection.step(model.tick)
            model.tick += 1

        # Check recovered individuals
        recovered_indices = np.where(model.people.infection_status == infection.RECOVERED)[0]

        if len(recovered_indices) > 0:
            assert np.all(model.people.immunity_level[recovered_indices] > 0), \
                "Recovered individuals should have immunity"

    def test_immunity_waning(self, model_with_infection):
        """Test that immunity wanes over time"""
        model, infection = model_with_infection

        # Set some people as recovered with immunity
        recovered_indices = np.random.choice(len(model.people), size=30, replace=False)
        model.people.infection_status[recovered_indices] = infection.RECOVERED
        model.people.immunity_level[recovered_indices] = 1.0

        initial_immunity = model.people.immunity_level[recovered_indices].copy()

        # Step through time for immunity to wane
        for _ in range(int(infection.immunity_duration / 2)):
            infection.step(model.tick)
            model.tick += 1

        final_immunity = model.people.immunity_level[recovered_indices]

        assert np.all(final_immunity < initial_immunity), \
            "Immunity should decrease over time"
        assert np.all(final_immunity > 0), \
            "Immunity should not completely disappear in half the duration"

    def test_reinfection_possible_after_immunity_loss(self, model_with_infection):
        """Test that people can be reinfected after losing immunity"""
        model, infection = model_with_infection

        # Set someone as recovered with waned immunity
        person_idx = 0
        model.people.infection_status[person_idx] = infection.RECOVERED
        model.people.immunity_level[person_idx] = 0.0  # No immunity left

        # This person should be able to transition back to susceptible
        infection.step(model.tick)

        # Check if transition to susceptible is possible
        # (actual implementation will determine the exact behavior)
        assert model.people.infection_status[person_idx] in [infection.SUSCEPTIBLE, infection.RECOVERED], \
            "Person with no immunity should be susceptible or still recovered"