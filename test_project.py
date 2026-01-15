#!/usr/bin/env python3
"""
Quick test script to verify the project structure and basic functionality.
"""

import sys
import os
from pathlib import Path

# Add src to path for imports
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

def test_imports():
    """Test that all modules can be imported."""
    print("Testing imports...")
    
    try:
        from generator import ControllableTextGenerator, ControlAttributes, GenerationConfig
        print("✅ Generator module imported successfully")
    except Exception as e:
        print(f"❌ Error importing generator: {e}")
        return False
    
    try:
        from dataset_generator import SyntheticDatasetGenerator, TextSample
        print("✅ Dataset generator module imported successfully")
    except Exception as e:
        print(f"❌ Error importing dataset_generator: {e}")
        return False
    
    try:
        from config import ConfigManager, AppConfig, ModelConfig
        print("✅ Config module imported successfully")
    except Exception as e:
        print(f"❌ Error importing config: {e}")
        return False
    
    return True

def test_basic_functionality():
    """Test basic functionality without loading models."""
    print("\nTesting basic functionality...")
    
    # Test ControlAttributes
    from generator import ControlAttributes
    attrs = ControlAttributes(sentiment="positive", style="formal")
    print(f"✅ ControlAttributes created: {attrs}")
    
    # Test GenerationConfig
    from generator import GenerationConfig
    config = GenerationConfig(max_length=100, temperature=0.8)
    print(f"✅ GenerationConfig created: max_length={config.max_length}, temperature={config.temperature}")
    
    # Test TextSample
    from dataset_generator import TextSample
    sample = TextSample(
        text="This is a test",
        sentiment="positive",
        style="formal",
        length="medium",
        topic="technology",
        formality="formal"
    )
    print(f"✅ TextSample created: {sample.text[:20]}...")
    
    # Test SyntheticDatasetGenerator
    from dataset_generator import SyntheticDatasetGenerator
    generator = SyntheticDatasetGenerator(seed=42)
    sample = generator.generate_sample()
    print(f"✅ SyntheticDatasetGenerator working: generated sample with {len(sample.text.split())} words")
    
    # Test ConfigManager
    from config import ConfigManager
    config_manager = ConfigManager()
    model_config = config_manager.get_model_config()
    print(f"✅ ConfigManager working: model_name={model_config.model_name}")
    
    return True

def test_project_structure():
    """Test that the project structure is correct."""
    print("\nTesting project structure...")
    
    required_dirs = ['src', 'web_app', 'data', 'models', 'config', 'tests']
    required_files = [
        'src/__init__.py',
        'src/generator.py',
        'src/dataset_generator.py',
        'src/config.py',
        'web_app/app.py',
        'cli.py',
        'example.py',
        'requirements.txt',
        '.gitignore',
        'README.md',
        'config/config.yaml'
    ]
    
    base_path = Path(__file__).parent
    
    # Check directories
    for dir_name in required_dirs:
        dir_path = base_path / dir_name
        if dir_path.exists():
            print(f"✅ Directory exists: {dir_name}")
        else:
            print(f"❌ Missing directory: {dir_name}")
            return False
    
    # Check files
    for file_name in required_files:
        file_path = base_path / file_name
        if file_path.exists():
            print(f"✅ File exists: {file_name}")
        else:
            print(f"❌ Missing file: {file_name}")
            return False
    
    return True

def main():
    """Main test function."""
    print("🧪 Controllable Text Generation - Project Test")
    print("=" * 60)
    
    success = True
    
    # Test project structure
    if not test_project_structure():
        success = False
    
    # Test imports
    if not test_imports():
        success = False
    
    # Test basic functionality
    if not test_basic_functionality():
        success = False
    
    print("\n" + "=" * 60)
    if success:
        print("🎉 All tests passed! The project is ready to use.")
        print("\nNext steps:")
        print("1. Install dependencies: pip install -r requirements.txt")
        print("2. Run web interface: streamlit run web_app/app.py")
        print("3. Try CLI: python cli.py interactive")
        print("4. Run example: python example.py")
    else:
        print("❌ Some tests failed. Please check the errors above.")
        return 1
    
    return 0

if __name__ == "__main__":
    sys.exit(main())
