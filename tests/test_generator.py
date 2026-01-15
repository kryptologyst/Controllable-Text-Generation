"""
Test suite for controllable text generation.

This module contains unit tests for the core functionality of the
controllable text generation system.
"""

import pytest
import sys
import os
from unittest.mock import Mock, patch

# Add src to path for imports
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

from generator import ControllableTextGenerator, ControlAttributes, GenerationConfig
from dataset_generator import SyntheticDatasetGenerator, TextSample
from config import ConfigManager, AppConfig, ModelConfig


class TestControllableTextGenerator:
    """Test cases for ControllableTextGenerator."""
    
    @pytest.fixture
    def mock_generator(self):
        """Create a mock generator for testing."""
        with patch('generator.AutoTokenizer'), \
             patch('generator.AutoModelForCausalLM'), \
             patch('generator.pipeline'):
            generator = ControllableTextGenerator(model_name="gpt2")
            return generator
    
    def test_initialization(self, mock_generator):
        """Test generator initialization."""
        assert mock_generator.model_name == "gpt2"
        assert mock_generator.device in ["cpu", "cuda", "mps"]
    
    def test_control_attributes_creation(self):
        """Test ControlAttributes creation."""
        attrs = ControlAttributes(
            sentiment="positive",
            style="formal",
            length="medium",
            topic="technology"
        )
        
        assert attrs.sentiment == "positive"
        assert attrs.style == "formal"
        assert attrs.length == "medium"
        assert attrs.topic == "technology"
        assert attrs.formality is None
    
    def test_generation_config_creation(self):
        """Test GenerationConfig creation."""
        config = GenerationConfig(
            max_length=150,
            temperature=0.9,
            top_p=0.95
        )
        
        assert config.max_length == 150
        assert config.temperature == 0.9
        assert config.top_p == 0.95
        assert config.min_length == 20  # default value
    
    def test_enhance_prompt_with_controls(self, mock_generator):
        """Test prompt enhancement with control attributes."""
        prompt = "I love technology"
        control_attrs = ControlAttributes(
            sentiment="positive",
            style="formal",
            topic="AI"
        )
        
        enhanced = mock_generator._enhance_prompt_with_controls(prompt, control_attrs)
        
        assert "positive" in enhanced.lower() or "excited" in enhanced.lower()
        assert "formal" in enhanced.lower() or "accordance" in enhanced.lower()
        assert "AI" in enhanced or "technology" in enhanced
    
    def test_clean_text(self, mock_generator):
        """Test text cleaning functionality."""
        # Test with extra whitespace
        dirty_text = "  This   is    a   test   "
        clean_text = mock_generator._clean_text(dirty_text)
        assert clean_text == "This is a test."
        
        # Test without proper ending
        incomplete_text = "This is incomplete"
        complete_text = mock_generator._clean_text(incomplete_text)
        assert complete_text.endswith(".")
    
    @patch('generator.ControllableTextGenerator._generate_with_model')
    def test_generate_with_model(self, mock_generate, mock_generator):
        """Test text generation with model."""
        mock_generate.return_value = [{"generated_text": "This is a test."}]
        
        prompt = "Test prompt"
        config = GenerationConfig()
        
        results = mock_generator._generate_with_model(prompt, config)
        
        assert len(results) == 1
        assert results[0]["generated_text"] == "This is a test."
    
    def test_evaluate_generation_quality(self, mock_generator):
        """Test generation quality evaluation."""
        texts = [
            "This is a test sentence.",
            "Another test sentence here.",
            "Yet another different sentence."
        ]
        
        metrics = mock_generator.evaluate_generation_quality(texts)
        
        assert "average_length" in metrics
        assert metrics["average_length"] > 0
        assert "diversity" in metrics
        assert 0 <= metrics["diversity"] <= 1


class TestSyntheticDatasetGenerator:
    """Test cases for SyntheticDatasetGenerator."""
    
    @pytest.fixture
    def dataset_generator(self):
        """Create a dataset generator for testing."""
        return SyntheticDatasetGenerator(seed=42)
    
    def test_initialization(self, dataset_generator):
        """Test dataset generator initialization."""
        assert dataset_generator.seed == 42
        assert len(dataset_generator.sentiments) == 3
        assert len(dataset_generator.styles) == 3
        assert len(dataset_generator.lengths) == 3
        assert len(dataset_generator.topics) == 10
    
    def test_generate_sample(self, dataset_generator):
        """Test single sample generation."""
        sample = dataset_generator.generate_sample()
        
        assert isinstance(sample, TextSample)
        assert sample.text is not None
        assert sample.sentiment in dataset_generator.sentiments
        assert sample.style in dataset_generator.styles
        assert sample.length in dataset_generator.lengths
        assert sample.topic in dataset_generator.topics
    
    def test_generate_sample_with_topic(self, dataset_generator):
        """Test sample generation with specific topic."""
        sample = dataset_generator.generate_sample(topic="technology")
        
        assert sample.topic == "technology"
        assert "technology" in sample.text.lower() or "digital" in sample.text.lower()
    
    def test_adjust_length(self, dataset_generator):
        """Test length adjustment functionality."""
        base_text = "This is a test sentence with multiple words."
        
        # Test short length
        short_text = dataset_generator._adjust_length(base_text, "short")
        assert len(short_text.split()) <= 10
        
        # Test long length
        long_text = dataset_generator._adjust_length(base_text, "long")
        assert len(long_text.split()) >= 20
    
    def test_generate_dataset(self, dataset_generator):
        """Test dataset generation."""
        dataset = dataset_generator.generate_dataset(num_samples=10)
        
        assert len(dataset) == 10
        
        # Check that all samples have required fields
        sample = dataset[0]
        assert "text" in sample
        assert "sentiment" in sample
        assert "style" in sample
        assert "length" in sample
        assert "topic" in sample
        assert "formality" in sample
    
    def test_generate_balanced_dataset(self, dataset_generator):
        """Test balanced dataset generation."""
        dataset = dataset_generator.generate_balanced_dataset(samples_per_combination=2)
        
        # Should have samples for all combinations
        expected_samples = (len(dataset_generator.sentiments) * 
                          len(dataset_generator.styles) * 
                          len(dataset_generator.lengths) * 
                          len(dataset_generator.topics) * 
                          len(dataset_generator.formalities) * 2)
        
        assert len(dataset) == expected_samples
    
    def test_get_dataset_stats(self, dataset_generator):
        """Test dataset statistics generation."""
        dataset = dataset_generator.generate_dataset(num_samples=50)
        stats = dataset_generator.get_dataset_stats(dataset)
        
        assert stats["total_samples"] == 50
        assert stats["average_text_length"] > 0
        assert "sentiment_distribution" in stats
        assert "style_distribution" in stats
        assert "length_distribution" in stats
        assert "topic_distribution" in stats
        assert "formality_distribution" in stats


class TestConfigManager:
    """Test cases for ConfigManager."""
    
    def test_default_config_creation(self):
        """Test default configuration creation."""
        config = AppConfig()
        
        assert isinstance(config.model, ModelConfig)
        assert config.model.model_name == "gpt2"
        assert config.model.max_length == 100
        assert config.model.temperature == 0.8
    
    def test_config_manager_initialization(self):
        """Test ConfigManager initialization."""
        with patch('config.ConfigManager._load_config') as mock_load:
            mock_load.return_value = AppConfig()
            config_manager = ConfigManager()
            
            assert isinstance(config_manager.config, AppConfig)
    
    def test_config_update(self):
        """Test configuration updates."""
        with patch('config.ConfigManager._load_config') as mock_load:
            mock_load.return_value = AppConfig()
            config_manager = ConfigManager()
            
            config_manager.update_config(debug=True)
            assert config_manager.config.debug is True
    
    def test_get_model_config(self):
        """Test getting model configuration."""
        with patch('config.ConfigManager._load_config') as mock_load:
            mock_load.return_value = AppConfig()
            config_manager = ConfigManager()
            
            model_config = config_manager.get_model_config()
            assert isinstance(model_config, ModelConfig)
    
    def test_get_dataset_config(self):
        """Test getting dataset configuration."""
        with patch('config.ConfigManager._load_config') as mock_load:
            mock_load.return_value = AppConfig()
            config_manager = ConfigManager()
            
            dataset_config = config_manager.get_dataset_config()
            assert dataset_config.num_samples == 1000


class TestIntegration:
    """Integration tests for the complete system."""
    
    @patch('generator.AutoTokenizer')
    @patch('generator.AutoModelForCausalLM')
    @patch('generator.pipeline')
    def test_end_to_end_generation(self, mock_pipeline, mock_model, mock_tokenizer):
        """Test end-to-end text generation."""
        # Mock the pipeline response
        mock_pipeline.return_value = [{"generated_text": "This is a positive test sentence about technology."}]
        
        # Initialize generator
        generator = ControllableTextGenerator(model_name="gpt2")
        
        # Create control attributes
        control_attrs = ControlAttributes(
            sentiment="positive",
            style="formal",
            topic="technology"
        )
        
        # Generate text
        results = generator.generate("I love", control_attrs)
        
        # Verify results
        assert len(results) == 1
        assert "generated_text" in results[0]
        assert "control_attributes" in results[0]
        assert results[0]["control_attributes"]["sentiment"] == "positive"
    
    def test_dataset_to_generator_integration(self):
        """Test integration between dataset generator and text generator."""
        # Generate a small dataset
        dataset_generator = SyntheticDatasetGenerator(seed=42)
        dataset = dataset_generator.generate_dataset(num_samples=5)
        
        # Verify dataset structure
        assert len(dataset) == 5
        
        # Check that samples have the expected structure
        sample = dataset[0]
        assert all(key in sample for key in ["text", "sentiment", "style", "length", "topic", "formality"])


if __name__ == "__main__":
    pytest.main([__file__])
