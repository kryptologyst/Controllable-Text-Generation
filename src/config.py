"""
Configuration management for controllable text generation.

This module provides configuration classes and utilities for managing
settings, logging, and other configuration aspects of the project.
"""

import os
import yaml
import logging
from typing import Dict, Any, Optional
from dataclasses import dataclass, asdict
from pathlib import Path


@dataclass
class ModelConfig:
    """Configuration for model settings."""
    model_name: str = "gpt2"
    device: str = "auto"
    use_pipeline: bool = True
    max_length: int = 100
    min_length: int = 20
    temperature: float = 0.8
    top_p: float = 0.9
    top_k: int = 50
    num_return_sequences: int = 1
    do_sample: bool = True


@dataclass
class DatasetConfig:
    """Configuration for dataset settings."""
    num_samples: int = 1000
    samples_per_combination: int = 50
    seed: int = 42
    topics: Optional[list] = None
    data_dir: str = "data"


@dataclass
class LoggingConfig:
    """Configuration for logging settings."""
    level: str = "INFO"
    format: str = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    file_path: Optional[str] = None
    console_output: bool = True


@dataclass
class AppConfig:
    """Main application configuration."""
    model: ModelConfig = ModelConfig()
    dataset: DatasetConfig = DatasetConfig()
    logging: LoggingConfig = LoggingConfig()
    debug: bool = False
    cache_dir: str = "cache"


class ConfigManager:
    """
    Configuration manager for the controllable text generation project.
    
    This class handles loading, saving, and managing configuration settings
    from YAML files and environment variables.
    """
    
    def __init__(self, config_path: Optional[str] = None):
        """
        Initialize the configuration manager.
        
        Args:
            config_path: Path to configuration file
        """
        self.config_path = config_path or "config/config.yaml"
        self.config = self._load_config()
        self._setup_logging()
    
    def _load_config(self) -> AppConfig:
        """Load configuration from file or create default."""
        if os.path.exists(self.config_path):
            try:
                with open(self.config_path, 'r') as f:
                    config_dict = yaml.safe_load(f)
                return self._dict_to_config(config_dict)
            except Exception as e:
                print(f"Error loading config from {self.config_path}: {e}")
                print("Using default configuration.")
        
        return AppConfig()
    
    def _dict_to_config(self, config_dict: Dict[str, Any]) -> AppConfig:
        """Convert dictionary to AppConfig object."""
        model_config = ModelConfig(**config_dict.get("model", {}))
        dataset_config = DatasetConfig(**config_dict.get("dataset", {}))
        logging_config = LoggingConfig(**config_dict.get("logging", {}))
        
        return AppConfig(
            model=model_config,
            dataset=dataset_config,
            logging=logging_config,
            debug=config_dict.get("debug", False),
            cache_dir=config_dict.get("cache_dir", "cache")
        )
    
    def _setup_logging(self) -> None:
        """Setup logging configuration."""
        logging_config = self.config.logging
        
        # Create formatter
        formatter = logging.Formatter(logging_config.format)
        
        # Setup root logger
        root_logger = logging.getLogger()
        root_logger.setLevel(getattr(logging, logging_config.level))
        
        # Clear existing handlers
        root_logger.handlers.clear()
        
        # Console handler
        if logging_config.console_output:
            console_handler = logging.StreamHandler()
            console_handler.setFormatter(formatter)
            root_logger.addHandler(console_handler)
        
        # File handler
        if logging_config.file_path:
            file_handler = logging.FileHandler(logging_config.file_path)
            file_handler.setFormatter(formatter)
            root_logger.addHandler(file_handler)
    
    def save_config(self, filepath: Optional[str] = None) -> None:
        """
        Save current configuration to file.
        
        Args:
            filepath: Optional custom filepath to save to
        """
        save_path = filepath or self.config_path
        
        # Ensure directory exists
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        
        # Convert to dictionary
        config_dict = asdict(self.config)
        
        # Save to YAML
        with open(save_path, 'w') as f:
            yaml.dump(config_dict, f, default_flow_style=False, indent=2)
    
    def get_model_config(self) -> ModelConfig:
        """Get model configuration."""
        return self.config.model
    
    def get_dataset_config(self) -> DatasetConfig:
        """Get dataset configuration."""
        return self.config.dataset
    
    def get_logging_config(self) -> LoggingConfig:
        """Get logging configuration."""
        return self.config.logging
    
    def update_config(self, **kwargs) -> None:
        """
        Update configuration with new values.
        
        Args:
            **kwargs: Configuration updates
        """
        for key, value in kwargs.items():
            if hasattr(self.config, key):
                setattr(self.config, key, value)
            else:
                print(f"Warning: Unknown configuration key: {key}")
    
    def get_cache_dir(self) -> str:
        """Get cache directory path."""
        cache_dir = self.config.cache_dir
        os.makedirs(cache_dir, exist_ok=True)
        return cache_dir
    
    def is_debug_mode(self) -> bool:
        """Check if debug mode is enabled."""
        return self.config.debug


def create_default_config_file(filepath: str = "config/config.yaml") -> None:
    """
    Create a default configuration file.
    
    Args:
        filepath: Path where to create the config file
    """
    default_config = AppConfig()
    config_dict = asdict(default_config)
    
    # Ensure directory exists
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    
    # Save to YAML
    with open(filepath, 'w') as f:
        yaml.dump(config_dict, f, default_flow_style=False, indent=2)
    
    print(f"Created default configuration file: {filepath}")


def load_config_from_env() -> AppConfig:
    """
    Load configuration from environment variables.
    
    Returns:
        AppConfig loaded from environment variables
    """
    model_config = ModelConfig(
        model_name=os.getenv("MODEL_NAME", "gpt2"),
        device=os.getenv("DEVICE", "auto"),
        use_pipeline=os.getenv("USE_PIPELINE", "true").lower() == "true",
        max_length=int(os.getenv("MAX_LENGTH", "100")),
        min_length=int(os.getenv("MIN_LENGTH", "20")),
        temperature=float(os.getenv("TEMPERATURE", "0.8")),
        top_p=float(os.getenv("TOP_P", "0.9")),
        top_k=int(os.getenv("TOP_K", "50")),
        num_return_sequences=int(os.getenv("NUM_RETURN_SEQUENCES", "1")),
        do_sample=os.getenv("DO_SAMPLE", "true").lower() == "true"
    )
    
    dataset_config = DatasetConfig(
        num_samples=int(os.getenv("NUM_SAMPLES", "1000")),
        samples_per_combination=int(os.getenv("SAMPLES_PER_COMBINATION", "50")),
        seed=int(os.getenv("SEED", "42")),
        data_dir=os.getenv("DATA_DIR", "data")
    )
    
    logging_config = LoggingConfig(
        level=os.getenv("LOG_LEVEL", "INFO"),
        format=os.getenv("LOG_FORMAT", "%(asctime)s - %(name)s - %(levelname)s - %(message)s"),
        file_path=os.getenv("LOG_FILE"),
        console_output=os.getenv("LOG_CONSOLE", "true").lower() == "true"
    )
    
    return AppConfig(
        model=model_config,
        dataset=dataset_config,
        logging=logging_config,
        debug=os.getenv("DEBUG", "false").lower() == "true",
        cache_dir=os.getenv("CACHE_DIR", "cache")
    )
