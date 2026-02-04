"""
Unit tests for the malaria Model class
"""

import pytest
import numpy as np
from laser.malaria.model import Model


class TestModel:
    """Test the malaria Model class initialization and basic functionality"""

    @pytest.fixture
    def basic_model(self):
        """Create a basic model instance for testing"""
        return Model()

    def test_model_initialization(self, basic_model):
        """Test that Model initializes with all required LaserFrames"""
        # Check that all LaserFrames are created
        assert hasattr(basic_model, 'people'), "Model should have 'people' LaserFrame"
        assert hasattr(basic_model, 'nodes'), "Model should have 'nodes' LaserFrame"
        assert hasattr(basic_model, 'mozzie_larvae'), "Model should have 'mozzie_larvae' LaserFrame"
        assert hasattr(basic_model, 'mozzie_adults'), "Model should have 'mozzie_adults' LaserFrame"

    def test_people_laserframe_properties(self, basic_model):
        """Test that people LaserFrame has required properties"""
        people = basic_model.people

        # Check required properties exist
        assert hasattr(people, 'age'), "People should have 'age' property"
        assert hasattr(people, 'infection_status'), "People should have 'infection_status' property"
        assert hasattr(people, 'immunity_level'), "People should have 'immunity_level' property"
        assert hasattr(people, 'node_id'), "People should have 'node_id' property"

    def test_mozzie_adults_laserframe_properties(self, basic_model):
        """Test that adult mosquito LaserFrame has required properties"""
        mozzie_adults = basic_model.mozzie_adults

        # Check required properties exist
        assert hasattr(mozzie_adults, 'age'), "Adult mosquitoes should have 'age' property"
        assert hasattr(mozzie_adults, 'infection_status'), "Adult mosquitoes should have 'infection_status' property"
        assert hasattr(mozzie_adults, 'blood_meal_status'), "Adult mosquitoes should have 'blood_meal_status' property"
        assert hasattr(mozzie_adults, 'node_id'), "Adult mosquitoes should have 'node_id' property"
        assert hasattr(mozzie_adults, 'sex'), "Adult mosquitoes should have 'sex' property"

    def test_mozzie_larvae_laserframe_properties(self, basic_model):
        """Test that larvae LaserFrame has required properties"""
        mozzie_larvae = basic_model.mozzie_larvae

        # Check required properties exist
        assert hasattr(mozzie_larvae, 'age'), "Larvae should have 'age' property"
        assert hasattr(mozzie_larvae, 'node_id'), "Larvae should have 'node_id' property"
        assert hasattr(mozzie_larvae, 'development_stage'), "Larvae should have 'development_stage' property"

    def test_nodes_laserframe_properties(self, basic_model):
        """Test that nodes LaserFrame has required properties"""
        nodes = basic_model.nodes

        # Check required properties exist
        assert hasattr(nodes, 'population'), "Nodes should have 'population' property"
        assert hasattr(nodes, 'mosquito_capacity'), "Nodes should have 'mosquito_capacity' property"
        assert hasattr(nodes, 'temperature'), "Nodes should have 'temperature' property"

    def test_model_has_components(self, basic_model):
        """Test that Model has components list"""
        assert hasattr(basic_model, 'components'), "Model should have 'components' attribute"
        assert isinstance(basic_model.components, list), "Components should be a list"

    def test_model_parameters(self, basic_model):
        """Test that Model has required parameters"""
        assert hasattr(basic_model, 'params'), "Model should have 'params' attribute"
        params = basic_model.params

        # Check for essential parameters
        assert hasattr(params, 'n_agents'), "Parameters should include 'n_agents'"
        assert hasattr(params, 'n_nodes'), "Parameters should include 'n_nodes'"
        assert hasattr(params, 'initial_mosquitoes'), "Parameters should include 'initial_mosquitoes'"
        assert hasattr(params, 'timestep'), "Parameters should include 'timestep'"

    def test_model_initialization_with_custom_params(self):
        """Test Model initialization with custom parameters"""
        custom_params = {
            'n_agents': 10000,
            'n_nodes': 5,
            'initial_mosquitoes': 50000,
            'timestep': 1.0  # days
        }

        model = Model(**custom_params)

        assert model.params.n_agents == 10000
        assert model.params.n_nodes == 5
        assert model.params.initial_mosquitoes == 50000
        assert model.params.timestep == 1.0

    def test_model_step_method(self, basic_model):
        """Test that Model has a step method that can be called"""
        assert hasattr(basic_model, 'step'), "Model should have 'step' method"
        assert callable(basic_model.step), "step should be callable"

        # Should be able to call step without errors
        basic_model.step()

    def test_model_run_method(self, basic_model):
        """Test that Model has a run method"""
        assert hasattr(basic_model, 'run'), "Model should have 'run' method"
        assert callable(basic_model.run), "run should be callable"

    @pytest.mark.integration
    def test_model_run_simulation(self):
        """Test running a short simulation"""
        model = Model(n_agents=100, n_nodes=1, initial_mosquitoes=1000)

        # Run for 10 timesteps
        model.run(n_steps=10)

        # Check that time has advanced
        assert model.tick == 10, "Model should have advanced 10 ticks"

        # Check that populations still exist
        assert len(model.people) > 0, "People should still exist after simulation"
        assert len(model.mozzie_adults) > 0, "Adult mosquitoes should still exist"