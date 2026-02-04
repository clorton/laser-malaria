"""
Unit tests for mosquito vector dynamics components
"""

import pytest
import numpy as np
from laser.malaria.vectors import MosquitoLifecycle, BloodFeeding
from laser.malaria.model import Model


class TestMosquitoLifecycle:
    """Test the MosquitoLifecycle component"""

    @pytest.fixture
    def model_with_vectors(self):
        """Create a model with mosquito lifecycle component"""
        model = Model(n_agents=100, n_nodes=1, initial_mosquitoes=1000)
        lifecycle = MosquitoLifecycle(model)
        model.components.append(lifecycle)
        return model, lifecycle

    def test_lifecycle_initialization(self, model_with_vectors):
        """Test MosquitoLifecycle component initialization"""
        model, lifecycle = model_with_vectors

        assert lifecycle.model == model
        assert hasattr(lifecycle, 'egg_duration'), "Should have egg_duration parameter"
        assert hasattr(lifecycle, 'larval_duration'), "Should have larval_duration parameter"
        assert hasattr(lifecycle, 'adult_lifespan'), "Should have adult_lifespan parameter"
        assert hasattr(lifecycle, 'eggs_per_batch'), "Should have eggs_per_batch parameter"

    def test_temperature_dependent_rates(self, model_with_vectors):
        """Test that development rates depend on temperature"""
        model, lifecycle = model_with_vectors

        # Set different temperatures for nodes
        model.nodes.temperature[0] = 20.0  # 20°C

        rate_20 = lifecycle.get_development_rate(20.0)

        model.nodes.temperature[0] = 30.0  # 30°C

        rate_30 = lifecycle.get_development_rate(30.0)

        assert rate_30 > rate_20, "Development should be faster at higher temperatures"

    def test_egg_laying(self, model_with_vectors):
        """Test that adult females lay eggs"""
        model, lifecycle = model_with_vectors

        # Set some mosquitoes as adult females who have blood fed
        female_indices = np.random.choice(len(model.mozzie_adults), size=50, replace=False)
        model.mozzie_adults.sex[female_indices] = 1  # Female
        model.mozzie_adults.blood_meal_status[female_indices] = 3  # Ready to lay eggs

        initial_larvae = len(model.mozzie_larvae)

        # Step to trigger egg laying
        lifecycle.step(model.tick)

        final_larvae = len(model.mozzie_larvae)

        assert final_larvae > initial_larvae, "New eggs/larvae should be created"

    def test_larval_development(self, model_with_vectors):
        """Test larvae develop over time"""
        model, lifecycle = model_with_vectors

        # Add some larvae
        initial_larvae_count = 100
        model.mozzie_larvae.add(initial_larvae_count)
        model.mozzie_larvae.age[-initial_larvae_count:] = 0.0
        model.mozzie_larvae.development_stage[-initial_larvae_count:] = 0  # Egg stage

        # Age the larvae through development
        for _ in range(int(lifecycle.egg_duration + lifecycle.larval_duration + 2)):
            lifecycle.step(model.tick)
            model.tick += 1

        # Some larvae should have emerged as adults
        adult_count = len(model.mozzie_adults)
        assert adult_count > 0, "Some larvae should have emerged as adults"

    def test_adult_mosquito_aging(self, model_with_vectors):
        """Test that adult mosquitoes age each timestep"""
        model, lifecycle = model_with_vectors

        initial_ages = model.mozzie_adults.age.copy()

        lifecycle.step(model.tick)

        final_ages = model.mozzie_adults.age

        age_increase = final_ages[:len(initial_ages)] - initial_ages
        expected_increase = model.params.timestep  # Age in days

        np.testing.assert_allclose(age_increase, expected_increase,
                                   err_msg="Mosquito ages should increase by timestep")

    def test_adult_mosquito_mortality(self, model_with_vectors):
        """Test that adult mosquitoes die based on lifespan"""
        model, lifecycle = model_with_vectors

        # Set some mosquitoes to old age
        old_indices = np.random.choice(len(model.mozzie_adults), size=20, replace=False)
        model.mozzie_adults.age[old_indices] = lifecycle.adult_lifespan - 1  # Near death

        initial_count = len(model.mozzie_adults)

        # Step multiple times
        for _ in range(5):
            lifecycle.step(model.tick)
            model.tick += 1

        final_count = len(model.mozzie_adults)

        assert final_count < initial_count, "Some old mosquitoes should have died"

    def test_larval_mortality(self, model_with_vectors):
        """Test that larvae experience mortality"""
        model, lifecycle = model_with_vectors

        # Add many larvae
        model.mozzie_larvae.add(500)

        initial_count = len(model.mozzie_larvae)

        # Run for several days
        for _ in range(10):
            lifecycle.step(model.tick)
            model.tick += 1

        final_count = len(model.mozzie_larvae)

        # Account for both mortality and emergence
        assert final_count < initial_count, \
            "Larval population should change due to mortality and/or emergence"

    def test_sex_ratio_at_emergence(self, model_with_vectors):
        """Test that emerging adults have appropriate sex ratio"""
        model, lifecycle = model_with_vectors

        # Clear existing adults
        model.mozzie_adults.clear()

        # Add larvae ready to emerge
        model.mozzie_larvae.add(200)
        model.mozzie_larvae.age[-200:] = lifecycle.larval_duration - 0.1

        # Let them emerge
        lifecycle.step(model.tick)

        # Check sex ratio (should be roughly 50:50)
        males = np.sum(model.mozzie_adults.sex == 0)
        females = np.sum(model.mozzie_adults.sex == 1)

        ratio = males / (males + females) if (males + females) > 0 else 0

        assert 0.3 < ratio < 0.7, "Sex ratio should be roughly balanced"


class TestBloodFeeding:
    """Test the BloodFeeding component"""

    @pytest.fixture
    def model_with_feeding(self):
        """Create a model with blood feeding component"""
        model = Model(n_agents=100, n_nodes=1, initial_mosquitoes=500)
        feeding = BloodFeeding(model)
        model.components.append(feeding)
        return model, feeding

    def test_feeding_initialization(self, model_with_feeding):
        """Test BloodFeeding component initialization"""
        model, feeding = model_with_feeding

        assert feeding.model == model
        assert hasattr(feeding, 'gonotrophic_cycle'), "Should have gonotrophic_cycle duration"
        assert hasattr(feeding, 'human_biting_rate'), "Should have human_biting_rate"
        assert hasattr(feeding, 'feeding_success_rate'), "Should have feeding_success_rate"

    def test_only_females_feed(self, model_with_feeding):
        """Test that only female mosquitoes attempt blood feeding"""
        model, feeding = model_with_feeding

        # Set half as males, half as females
        n_mosquitoes = len(model.mozzie_adults)
        model.mozzie_adults.sex[:n_mosquitoes//2] = 0  # Male
        model.mozzie_adults.sex[n_mosquitoes//2:] = 1  # Female

        # Reset blood meal status
        model.mozzie_adults.blood_meal_status[:] = 0

        # Run feeding
        feeding.step(model.tick)

        # Check that only females have blood meal status > 0
        males = model.mozzie_adults.sex == 0
        females = model.mozzie_adults.sex == 1

        assert np.all(model.mozzie_adults.blood_meal_status[males] == 0), \
            "Males should not blood feed"

        # At least some females should have fed
        assert np.any(model.mozzie_adults.blood_meal_status[females] > 0), \
            "Some females should have blood fed"

    def test_gonotrophic_cycle_progression(self, model_with_feeding):
        """Test that blood meal status progresses through gonotrophic cycle"""
        model, feeding = model_with_feeding

        # Set some females as recently fed
        female_indices = np.where(model.mozzie_adults.sex == 1)[0][:20]
        model.mozzie_adults.blood_meal_status[female_indices] = 1  # Just fed

        # Progress through cycle
        for day in range(int(feeding.gonotrophic_cycle)):
            feeding.step(model.tick)
            model.tick += 1

            # Status should increment each day
            expected_status = min(day + 2, feeding.gonotrophic_cycle)
            actual_status = model.mozzie_adults.blood_meal_status[female_indices[0]]

            assert actual_status >= expected_status or actual_status == 0, \
                f"Blood meal status should progress through cycle"

    def test_feeding_rate_limits(self, model_with_feeding):
        """Test that feeding rate is constrained by human availability"""
        model, feeding = model_with_feeding

        # Set up scenario with many hungry mosquitoes and few humans
        model.mozzie_adults.add(1000)  # Many mosquitoes
        model.mozzie_adults.sex[-1000:] = 1  # All female
        model.mozzie_adults.blood_meal_status[-1000:] = 0  # All hungry

        # Limit human population
        model.people.clear()
        model.people.add(10)  # Very few humans

        initial_unfed = np.sum(model.mozzie_adults.blood_meal_status == 0)

        # Attempt feeding
        feeding.step(model.tick)

        final_unfed = np.sum(model.mozzie_adults.blood_meal_status == 0)
        mosquitoes_fed = initial_unfed - final_unfed

        # Not all mosquitoes should successfully feed due to limited hosts
        assert mosquitoes_fed < initial_unfed, \
            "Not all mosquitoes should feed when hosts are limited"
        assert mosquitoes_fed > 0, "Some mosquitoes should successfully feed"

    def test_feeding_success_rate(self, model_with_feeding):
        """Test that feeding success is probabilistic"""
        model, feeding = model_with_feeding

        # Set feeding success rate to intermediate value
        feeding.feeding_success_rate = 0.5

        # Setup hungry females
        n_females = 100
        model.mozzie_adults.clear()
        model.mozzie_adults.add(n_females)
        model.mozzie_adults.sex[:] = 1  # All female
        model.mozzie_adults.blood_meal_status[:] = 0  # All hungry

        # Ensure enough humans
        model.people.clear()
        model.people.add(200)

        # Run feeding multiple times to get statistics
        total_fed = 0
        n_trials = 10

        for _ in range(n_trials):
            model.mozzie_adults.blood_meal_status[:] = 0  # Reset
            feeding.step(model.tick)
            total_fed += np.sum(model.mozzie_adults.blood_meal_status > 0)

        avg_fed = total_fed / n_trials

        # Should be roughly around success rate * attempting mosquitoes
        # Allow for statistical variation
        expected = n_females * feeding.feeding_success_rate * feeding.human_biting_rate

        assert 0.3 * expected < avg_fed < 1.7 * expected, \
            "Feeding success should be probabilistic around expected rate"

    def test_ready_to_lay_eggs_after_cycle(self, model_with_feeding):
        """Test that females are ready to lay eggs after completing gonotrophic cycle"""
        model, feeding = model_with_feeding

        # Set a female as having completed cycle
        female_idx = np.where(model.mozzie_adults.sex == 1)[0][0]
        model.mozzie_adults.blood_meal_status[female_idx] = feeding.gonotrophic_cycle

        # This mosquito should be ready to lay eggs
        ready_to_lay = feeding.get_egg_laying_females()

        assert female_idx in ready_to_lay, \
            "Female completing gonotrophic cycle should be ready to lay eggs"