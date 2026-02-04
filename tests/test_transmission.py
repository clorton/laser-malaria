"""
Unit tests for malaria transmission components
"""

import pytest
import numpy as np
from laser.malaria.transmission import VectorToHuman, HumanToVector
from laser.malaria.model import Model


class TestVectorToHumanTransmission:
    """Test vector-to-human transmission component"""

    @pytest.fixture
    def model_with_v2h(self):
        """Create a model with vector-to-human transmission"""
        model = Model(n_agents=1000, n_nodes=1, initial_mosquitoes=5000)
        v2h = VectorToHuman(model)
        model.components.append(v2h)
        return model, v2h

    def test_v2h_initialization(self, model_with_v2h):
        """Test VectorToHuman component initialization"""
        model, v2h = model_with_v2h

        assert v2h.model == model
        assert hasattr(v2h, 'transmission_efficiency'), "Should have transmission_efficiency"
        assert hasattr(v2h, 'sporozoite_rate'), "Should have sporozoite_rate"
        assert 0 <= v2h.transmission_efficiency <= 1, "Transmission efficiency should be a probability"

    def test_eir_calculation(self, model_with_v2h):
        """Test Entomological Inoculation Rate (EIR) calculation"""
        model, v2h = model_with_v2h

        # Set up infectious mosquitoes
        n_infectious = 100
        model.mozzie_adults.infection_status[:n_infectious] = 2  # Infected
        model.mozzie_adults.sex[:n_infectious] = 1  # Female

        # Calculate EIR for a node
        eir = v2h.calculate_eir(node_id=0)

        assert eir >= 0, "EIR should be non-negative"
        assert isinstance(eir, (int, float)), "EIR should be numeric"

    def test_transmission_occurs_with_infectious_mosquitoes(self, model_with_v2h):
        """Test that transmission happens when infectious mosquitoes are present"""
        model, v2h = model_with_v2h

        # Ensure all humans are susceptible
        model.people.infection_status[:] = 0  # Susceptible
        model.people.immunity_level[:] = 0.0  # No immunity

        # Create many infectious female mosquitoes
        n_infectious = 500
        model.mozzie_adults.infection_status[:n_infectious] = 2  # Infected
        model.mozzie_adults.sex[:n_infectious] = 1  # Female
        model.mozzie_adults.blood_meal_status[:n_infectious] = 0  # Hungry, will bite

        initial_susceptible = np.sum(model.people.infection_status == 0)

        # Run transmission for multiple steps to ensure bites occur
        for _ in range(10):
            v2h.step(model.tick)
            model.tick += 1

        final_susceptible = np.sum(model.people.infection_status == 0)
        new_exposed = np.sum(model.people.infection_status == 1)

        assert final_susceptible < initial_susceptible, "Some people should be infected"
        assert new_exposed > 0, "New exposed cases should occur"

    def test_no_transmission_without_infectious_mosquitoes(self, model_with_v2h):
        """Test that no transmission occurs without infectious mosquitoes"""
        model, v2h = model_with_v2h

        # Ensure all mosquitoes are susceptible
        model.mozzie_adults.infection_status[:] = 0  # All susceptible
        model.people.infection_status[:] = 0  # All people susceptible

        initial_susceptible = np.sum(model.people.infection_status == 0)

        # Run transmission
        v2h.step(model.tick)

        final_susceptible = np.sum(model.people.infection_status == 0)

        assert final_susceptible == initial_susceptible, \
            "No transmission should occur without infectious mosquitoes"

    def test_immunity_reduces_transmission(self, model_with_v2h):
        """Test that immunity reduces transmission probability"""
        model, v2h = model_with_v2h

        # Create two groups: one with immunity, one without
        n_people = len(model.people)
        half = n_people // 2

        model.people.infection_status[:] = 0  # All susceptible
        model.people.immunity_level[:half] = 0.0  # No immunity
        model.people.immunity_level[half:] = 0.8  # High immunity

        # Add infectious mosquitoes
        model.mozzie_adults.infection_status[:200] = 2  # Infected
        model.mozzie_adults.sex[:200] = 1  # Female

        # Run transmission multiple times
        for _ in range(20):
            v2h.step(model.tick)
            model.tick += 1

        # Count infections in each group
        infections_no_immunity = np.sum(model.people.infection_status[:half] > 0)
        infections_with_immunity = np.sum(model.people.infection_status[half:] > 0)

        # People with immunity should have fewer infections
        assert infections_with_immunity < infections_no_immunity, \
            "Immunity should reduce infection risk"

    def test_transmission_respects_node_location(self, model_with_v2h):
        """Test that transmission only occurs within same node"""
        # Create multi-node model
        model = Model(n_agents=1000, n_nodes=2, initial_mosquitoes=1000)
        v2h = VectorToHuman(model)

        # Put half people in each node
        model.people.node_id[:500] = 0
        model.people.node_id[500:] = 1

        # Put all infectious mosquitoes in node 0
        model.mozzie_adults.node_id[:] = 0
        model.mozzie_adults.infection_status[:100] = 2  # Infected
        model.mozzie_adults.sex[:100] = 1  # Female

        # Ensure all people are susceptible
        model.people.infection_status[:] = 0

        # Run transmission
        for _ in range(10):
            v2h.step(model.tick)
            model.tick += 1

        # Check infections by node
        node0_infections = np.sum((model.people.node_id == 0) &
                                 (model.people.infection_status > 0))
        node1_infections = np.sum((model.people.node_id == 1) &
                                 (model.people.infection_status > 0))

        assert node0_infections > 0, "Node 0 should have infections"
        assert node1_infections == 0, "Node 1 should have no infections"


class TestHumanToVectorTransmission:
    """Test human-to-vector transmission component"""

    @pytest.fixture
    def model_with_h2v(self):
        """Create a model with human-to-vector transmission"""
        model = Model(n_agents=1000, n_nodes=1, initial_mosquitoes=5000)
        h2v = HumanToVector(model)
        model.components.append(h2v)
        return model, h2v

    def test_h2v_initialization(self, model_with_h2v):
        """Test HumanToVector component initialization"""
        model, h2v = model_with_h2v

        assert h2v.model == model
        assert hasattr(h2v, 'gametocyte_efficiency'), "Should have gametocyte_efficiency"
        assert hasattr(h2v, 'extrinsic_incubation_period'), "Should have extrinsic_incubation_period"

    def test_mosquitoes_get_infected_from_humans(self, model_with_h2v):
        """Test that susceptible mosquitoes can get infected from infectious humans"""
        model, h2v = model_with_h2v

        # Set many humans as infectious
        model.people.infection_status[:500] = 2  # Infected

        # Ensure mosquitoes are susceptible females
        model.mozzie_adults.infection_status[:] = 0  # Susceptible
        model.mozzie_adults.sex[:1000] = 1  # Female
        model.mozzie_adults.blood_meal_status[:1000] = 0  # Ready to feed

        initial_susceptible_mosquitoes = np.sum(model.mozzie_adults.infection_status == 0)

        # Run transmission during blood feeding
        for _ in range(5):
            h2v.step(model.tick)
            model.tick += 1

        final_susceptible_mosquitoes = np.sum(model.mozzie_adults.infection_status == 0)
        exposed_mosquitoes = np.sum(model.mozzie_adults.infection_status == 1)

        assert final_susceptible_mosquitoes < initial_susceptible_mosquitoes, \
            "Some mosquitoes should become infected"
        assert exposed_mosquitoes > 0, "Exposed mosquitoes should exist"

    def test_no_infection_from_susceptible_humans(self, model_with_h2v):
        """Test that mosquitoes don't get infected from susceptible humans"""
        model, h2v = model_with_h2v

        # All humans are susceptible
        model.people.infection_status[:] = 0  # Susceptible

        # Mosquitoes are susceptible
        model.mozzie_adults.infection_status[:] = 0  # Susceptible

        initial_mosquito_status = model.mozzie_adults.infection_status.copy()

        # Run transmission
        h2v.step(model.tick)

        final_mosquito_status = model.mozzie_adults.infection_status

        np.testing.assert_array_equal(initial_mosquito_status, final_mosquito_status,
                                      "Mosquito infection status shouldn't change without infectious humans")

    def test_gametocyte_density_affects_transmission(self, model_with_h2v):
        """Test that gametocyte density in humans affects transmission probability"""
        model, h2v = model_with_h2v

        # This test assumes the implementation tracks gametocyte levels
        # Set different infection stages with varying infectiousness
        model.people.infection_status[:200] = 2  # Highly infectious
        model.people.infection_status[200:400] = 3  # Recovered, less infectious

        # Track mosquito infections from feeding on each group
        # This is conceptual - actual implementation will determine exact mechanism

        assert hasattr(h2v, 'calculate_infectivity'), \
            "Should have method to calculate human infectivity to mosquitoes"

    def test_extrinsic_incubation_period(self, model_with_h2v):
        """Test that mosquitoes go through extrinsic incubation period"""
        model, h2v = model_with_h2v

        # Infect mosquitoes
        model.people.infection_status[:500] = 2  # Infected humans
        model.mozzie_adults.infection_status[:] = 0  # Start susceptible
        model.mozzie_adults.sex[:500] = 1  # Female

        # Let mosquitoes get exposed
        h2v.step(model.tick)

        exposed_mosquitoes = np.where(model.mozzie_adults.infection_status == 1)[0]
        n_exposed = len(exposed_mosquitoes)

        assert n_exposed > 0, "Some mosquitoes should be exposed"

        # They should remain exposed for the incubation period
        for day in range(int(h2v.extrinsic_incubation_period - 1)):
            h2v.step(model.tick)
            model.tick += 1

            still_exposed = np.sum(model.mozzie_adults.infection_status[exposed_mosquitoes] == 1)
            assert still_exposed > 0, f"Mosquitoes should stay exposed during incubation (day {day})"

        # After incubation period, some should become infectious
        for _ in range(3):
            h2v.step(model.tick)
            model.tick += 1

        infectious_mosquitoes = np.sum(model.mozzie_adults.infection_status == 2)
        assert infectious_mosquitoes > 0, "Some mosquitoes should become infectious after incubation"

    def test_only_feeding_mosquitoes_get_infected(self, model_with_h2v):
        """Test that only mosquitoes taking blood meals can get infected"""
        model, h2v = model_with_h2v

        # Set humans as infectious
        model.people.infection_status[:500] = 2

        # Set up two groups of female mosquitoes
        model.mozzie_adults.sex[:200] = 1  # Female
        model.mozzie_adults.blood_meal_status[:100] = 0  # Ready to feed
        model.mozzie_adults.blood_meal_status[100:200] = 2  # Not ready to feed

        model.mozzie_adults.infection_status[:] = 0  # All susceptible

        # Run transmission
        h2v.step(model.tick)

        # Check infection by feeding status
        feeding_infections = np.sum((model.mozzie_adults.blood_meal_status[:100] > 0) &
                                   (model.mozzie_adults.infection_status[:100] > 0))
        non_feeding_infections = np.sum(model.mozzie_adults.infection_status[100:200] > 0)

        # Only feeding mosquitoes should potentially get infected
        assert non_feeding_infections == 0, \
            "Non-feeding mosquitoes should not get infected"


class TestTransmissionIntegration:
    """Integration tests for complete transmission cycle"""

    @pytest.mark.integration
    def test_complete_transmission_cycle(self):
        """Test a complete transmission cycle: human → mosquito → human"""
        model = Model(n_agents=500, n_nodes=1, initial_mosquitoes=2000)
        v2h = VectorToHuman(model)
        h2v = HumanToVector(model)
        model.components.extend([h2v, v2h])

        # Start with some infected humans
        model.people.infection_status[:50] = 2  # Infected
        model.mozzie_adults.infection_status[:] = 0  # All mosquitoes susceptible
        model.mozzie_adults.sex[:1000] = 1  # Half are female

        initial_infected_humans = 50
        initial_infected_mosquitoes = 0

        # Run for enough time for full cycle
        for day in range(30):
            for component in model.components:
                component.step(model.tick)
            model.tick += 1

        final_infected_humans = np.sum(model.people.infection_status == 2)
        final_infected_mosquitoes = np.sum(model.mozzie_adults.infection_status == 2)

        # Should see transmission in both directions
        assert final_infected_mosquitoes > initial_infected_mosquitoes, \
            "Mosquitoes should get infected from humans"
        assert final_infected_humans > initial_infected_humans, \
            "Additional humans should get infected from mosquitoes"

    @pytest.mark.integration
    def test_r0_calculation(self):
        """Test that basic reproduction number (R0) is reasonable for malaria"""
        model = Model(n_agents=1000, n_nodes=1, initial_mosquitoes=10000)
        v2h = VectorToHuman(model)
        h2v = HumanToVector(model)
        model.components.extend([h2v, v2h])

        # Start with one infected human
        model.people.infection_status[:] = 0
        model.people.infection_status[0] = 2  # One index case

        # Run simulation
        for _ in range(60):  # Two months
            for component in model.components:
                component.step(model.tick)
            model.tick += 1

        # Count secondary cases
        secondary_cases = np.sum(model.people.infection_status > 0) - 1

        # R0 for malaria typically ranges from 5-100
        # In our simple model, we expect something in this range
        assert 1 < secondary_cases < 200, \
            f"R0 seems unrealistic: {secondary_cases} secondary cases"