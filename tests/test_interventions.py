"""
Unit tests for malaria intervention components
"""

import pytest
import numpy as np
from laser.malaria.interventions import ITN
from laser.malaria.model import Model


class TestITN:
    """Test Insecticide-Treated Net intervention"""

    @pytest.fixture
    def model_with_itn(self):
        """Create a model with ITN intervention"""
        model = Model(n_agents=1000, n_nodes=1, initial_mosquitoes=5000)
        itn = ITN(model)
        model.components.append(itn)
        return model, itn

    def test_itn_initialization(self, model_with_itn):
        """Test ITN component initialization"""
        model, itn = model_with_itn

        assert itn.model == model
        assert hasattr(itn, 'coverage'), "ITN should have coverage parameter"
        assert hasattr(itn, 'efficacy'), "ITN should have efficacy parameter"
        assert hasattr(itn, 'killing_effect'), "ITN should have killing_effect parameter"
        assert hasattr(itn, 'repelling_effect'), "ITN should have repelling_effect parameter"

    def test_itn_coverage_distribution(self, model_with_itn):
        """Test that ITN coverage is properly distributed"""
        model, itn = model_with_itn

        # Set coverage to 60%
        itn.coverage = 0.6

        # Distribute nets
        itn.distribute_nets()

        # Check that approximately 60% of people have nets
        people_with_nets = np.sum(model.people.has_itn)
        coverage_achieved = people_with_nets / len(model.people)

        assert 0.55 < coverage_achieved < 0.65, \
            "ITN coverage should be close to target"

    def test_itn_reduces_biting(self, model_with_itn):
        """Test that ITNs reduce mosquito biting rate"""
        model, itn = model_with_itn

        # Set up two groups: with and without ITNs
        half = len(model.people) // 2
        model.people.has_itn[:half] = True  # First half has ITNs
        model.people.has_itn[half:] = False  # Second half doesn't

        # Track bites on each group
        # This is conceptual - actual implementation will determine mechanism
        itn.efficacy = 0.5  # 50% reduction in biting

        baseline_biting_rate = 0.2  # Bites per person per night
        protected_rate = itn.calculate_protected_biting_rate(baseline_biting_rate)

        assert protected_rate < baseline_biting_rate, \
            "ITNs should reduce biting rate"
        assert protected_rate == baseline_biting_rate * (1 - itn.efficacy), \
            "Biting reduction should match efficacy"

    def test_itn_kills_mosquitoes(self, model_with_itn):
        """Test that ITNs increase mosquito mortality"""
        model, itn = model_with_itn

        # Give everyone ITNs
        model.people.has_itn[:] = True
        itn.killing_effect = 0.3  # 30% of mosquitoes die on contact

        # Set up mosquitoes attempting to bite
        n_mosquitoes = len(model.mozzie_adults)
        model.mozzie_adults.sex[:] = 1  # All female
        model.mozzie_adults.blood_meal_status[:] = 0  # All ready to feed

        initial_count = n_mosquitoes

        # Apply ITN effects during feeding
        itn.step(model.tick)

        final_count = len(model.mozzie_adults)

        assert final_count < initial_count, \
            "Some mosquitoes should die from ITN contact"

    def test_itn_effect_by_node(self, model_with_itn):
        """Test that ITN effects can vary by node"""
        # Create multi-node model
        model = Model(n_agents=1000, n_nodes=2, initial_mosquitoes=2000)
        itn = ITN(model)

        # Different coverage in different nodes
        model.nodes.itn_coverage[0] = 0.8  # 80% coverage in node 0
        model.nodes.itn_coverage[1] = 0.2  # 20% coverage in node 1

        # Distribute by node
        itn.distribute_nets_by_node()

        # Check coverage in each node
        node0_people = model.people.node_id == 0
        node1_people = model.people.node_id == 1

        node0_coverage = np.mean(model.people.has_itn[node0_people])
        node1_coverage = np.mean(model.people.has_itn[node1_people])

        assert 0.75 < node0_coverage < 0.85, "Node 0 should have ~80% coverage"
        assert 0.15 < node1_coverage < 0.25, "Node 1 should have ~20% coverage"

    def test_itn_decay_over_time(self, model_with_itn):
        """Test that ITN effectiveness decays over time"""
        model, itn = model_with_itn

        # Set decay parameters
        itn.decay_rate = 1.0 / 365.0  # Lose effectiveness over 1 year

        # Give everyone new ITNs
        model.people.has_itn[:] = True
        model.people.itn_age[:] = 0.0  # Brand new

        initial_efficacy = itn.efficacy

        # Age the ITNs for 6 months
        for day in range(180):
            itn.step(model.tick)
            model.tick += 1

        # Calculate current efficacy based on age
        avg_itn_age = np.mean(model.people.itn_age[model.people.has_itn])
        current_efficacy = itn.calculate_efficacy_with_decay(avg_itn_age)

        assert current_efficacy < initial_efficacy, \
            "ITN efficacy should decrease over time"
        assert current_efficacy > 0, \
            "ITN should still have some efficacy after 6 months"

    @pytest.mark.integration
    def test_itn_impact_on_transmission(self):
        """Test that ITNs reduce malaria transmission"""
        from laser.malaria.transmission import VectorToHuman

        model = Model(n_agents=500, n_nodes=1, initial_mosquitoes=2000)
        itn = ITN(model)
        v2h = VectorToHuman(model)
        model.components.extend([itn, v2h])

        # Set up infectious mosquitoes
        model.mozzie_adults.infection_status[:200] = 2  # Infected
        model.mozzie_adults.sex[:200] = 1  # Female

        # Run two scenarios: with and without ITNs
        # Scenario 1: No ITNs
        model.people.has_itn[:] = False
        model.people.infection_status[:] = 0  # All susceptible

        for _ in range(30):
            v2h.step(model.tick)
            model.tick += 1

        infections_without_itn = np.sum(model.people.infection_status > 0)

        # Reset for scenario 2: With ITNs
        model.tick = 0
        model.people.infection_status[:] = 0  # Reset to susceptible
        model.people.has_itn[:] = True  # Everyone has ITN
        itn.efficacy = 0.5

        for _ in range(30):
            itn.step(model.tick)  # Apply ITN effects
            v2h.step(model.tick)
            model.tick += 1

        infections_with_itn = np.sum(model.people.infection_status > 0)

        assert infections_with_itn < infections_without_itn, \
            "ITNs should reduce transmission"