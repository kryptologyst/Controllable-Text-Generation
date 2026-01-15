# Controllable Text Generation

A state-of-the-art implementation of controllable text generation using transformer models. This project allows you to generate text with precise control over various attributes such as sentiment, style, length, topic, and formality.

## Features

- **Multi-Attribute Control**: Control sentiment, style, length, topic, and formality
- **State-of-the-Art Models**: Support for GPT-2, DistilGPT-2, and other transformer models
- **Multiple Interfaces**: Web UI (Streamlit), CLI, and Python API
- **Synthetic Dataset Generation**: Create balanced datasets for training and evaluation
- **Flexible Configuration**: YAML-based configuration with environment variable support
- **Quality Evaluation**: Built-in metrics for generation quality assessment
- **Modern Architecture**: Type hints, logging, error handling, and best practices

## Quick Start

### Installation

1. **Clone the repository**:
   ```bash
   git clone https://github.com/kryptologyst/Controllable-Text-Generation.git
   cd Controllable-Text-Generation
   ```

2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

3. **Run the web interface**:
   ```bash
   streamlit run web_app/app.py
   ```

### Basic Usage

#### Web Interface
```bash
streamlit run web_app/app.py
```
Open your browser to `http://localhost:8501` and start generating controlled text!

#### Command Line Interface
```bash
# Generate text with positive sentiment
python cli.py generate "I love technology" --sentiment positive

# Generate multiple sequences with custom parameters
python cli.py generate "The future is bright" --sentiment positive --num-sequences 3 --temperature 0.9

# Interactive mode
python cli.py interactive
```

#### Python API
```python
from src.generator import ControllableTextGenerator, ControlAttributes, GenerationConfig

# Initialize generator
generator = ControllableTextGenerator(model_name="gpt2")

# Define control attributes
control_attrs = ControlAttributes(
    sentiment="positive",
    style="formal",
    length="medium",
    topic="technology"
)

# Generate text
results = generator.generate(
    "I feel excited about the future",
    control_attrs,
    GenerationConfig(max_length=100, temperature=0.8)
)

print(results[0]["generated_text"])
```

## 📁 Project Structure

```
controllable-text-generation/
├── src/                          # Core source code
│   ├── __init__.py
│   ├── generator.py              # Main text generation module
│   ├── dataset_generator.py     # Synthetic dataset generation
│   └── config.py                # Configuration management
├── web_app/                      # Streamlit web interface
│   └── app.py
├── data/                         # Data directory
├── models/                       # Model storage
├── config/                       # Configuration files
├── tests/                        # Test files
├── cli.py                        # Command-line interface
├── requirements.txt              # Python dependencies
├── .gitignore                    # Git ignore rules
└── README.md                     # This file
```

## Control Attributes

### Sentiment Control
- **positive**: Generate optimistic, enthusiastic text
- **negative**: Generate pessimistic, critical text  
- **neutral**: Generate objective, factual text

### Style Control
- **formal**: Professional, academic writing style
- **casual**: Conversational, relaxed writing style
- **technical**: Precise, domain-specific writing style

### Length Control
- **short**: Concise, brief text (8-15 words)
- **medium**: Moderate length text (15-25 words)
- **long**: Detailed, comprehensive text (25+ words)

### Topic Control
Specify any topic to focus the generation on specific domains:
- technology, science, business, health, education
- environment, politics, entertainment, sports, travel

### Formality Control
- **formal**: Professional, structured language
- **informal**: Casual, conversational language

## 🔧 Configuration

### YAML Configuration
Create a `config/config.yaml` file:

```yaml
model:
  model_name: "gpt2"
  device: "auto"
  max_length: 100
  temperature: 0.8
  top_p: 0.9
  top_k: 50

dataset:
  num_samples: 1000
  samples_per_combination: 50
  seed: 42

logging:
  level: "INFO"
  console_output: true
  file_path: "logs/app.log"

debug: false
cache_dir: "cache"
```

### Environment Variables
```bash
export MODEL_NAME="gpt2"
export DEVICE="cuda"
export MAX_LENGTH="100"
export TEMPERATURE="0.8"
export LOG_LEVEL="INFO"
```

## Dataset Generation

Generate synthetic datasets for training and evaluation:

```bash
# Generate 1000 samples
python cli.py dataset --num-samples 1000 --output data/synthetic_dataset

# Generate balanced dataset
python cli.py dataset --balanced --samples-per-combination 50 --output data/balanced_dataset
```

```python
from src.dataset_generator import SyntheticDatasetGenerator

# Initialize generator
generator = SyntheticDatasetGenerator(seed=42)

# Generate dataset
dataset = generator.generate_dataset(num_samples=1000)

# Get statistics
stats = generator.get_dataset_stats(dataset)
print(f"Total samples: {stats['total_samples']}")
print(f"Average length: {stats['average_text_length']:.1f} words")
```

## Examples

### Example 1: Sentiment-Controlled Generation
```python
from src.generator import ControllableTextGenerator, ControlAttributes

generator = ControllableTextGenerator()

# Positive sentiment
positive_attrs = ControlAttributes(sentiment="positive")
positive_text = generator.generate("The weather today is", positive_attrs)

# Negative sentiment  
negative_attrs = ControlAttributes(sentiment="negative")
negative_text = generator.generate("The weather today is", negative_attrs)

print("Positive:", positive_text[0]["generated_text"])
print("Negative:", negative_text[0]["generated_text"])
```

### Example 2: Style-Controlled Generation
```python
# Formal style
formal_attrs = ControlAttributes(style="formal")
formal_text = generator.generate("I think we should", formal_attrs)

# Casual style
casual_attrs = ControlAttributes(style="casual") 
casual_text = generator.generate("I think we should", casual_attrs)

print("Formal:", formal_text[0]["generated_text"])
print("Casual:", casual_text[0]["generated_text"])
```

### Example 3: Multi-Attribute Control
```python
# Complex control
complex_attrs = ControlAttributes(
    sentiment="positive",
    style="technical", 
    length="long",
    topic="artificial intelligence",
    formality="formal"
)

complex_text = generator.generate(
    "The future of AI",
    complex_attrs,
    GenerationConfig(max_length=150, temperature=0.7)
)

print("Complex:", complex_text[0]["generated_text"])
```

## Quality Evaluation

Evaluate the quality of generated texts:

```python
# Generate multiple texts
texts = []
for i in range(5):
    result = generator.generate("Sample prompt", control_attrs)
    texts.append(result[0]["generated_text"])

# Evaluate quality
metrics = generator.evaluate_generation_quality(texts)
print(f"Average length: {metrics['average_length']:.1f} words")
print(f"Diversity score: {metrics['diversity']:.3f}")
```

## Testing

Run the test suite:

```bash
# Run all tests
pytest tests/

# Run with coverage
pytest --cov=src tests/

# Run specific test
pytest tests/test_generator.py
```

## Advanced Usage

### Custom Model Integration
```python
# Use custom model
generator = ControllableTextGenerator(
    model_name="microsoft/DialoGPT-medium",
    device="cuda",
    use_pipeline=False
)
```

### Batch Generation
```python
# Generate for multiple prompts
prompts = [
    "I love technology",
    "Science is amazing", 
    "Business is challenging"
]

results = generator.generate_batch(
    prompts,
    ControlAttributes(sentiment="positive"),
    GenerationConfig(num_return_sequences=2)
)
```

### Custom Configuration
```python
from src.config import ConfigManager

# Load custom config
config_manager = ConfigManager("config/custom.yaml")

# Update configuration
config_manager.update_config(debug=True, cache_dir="custom_cache")

# Save configuration
config_manager.save_config("config/updated.yaml")
```

## Troubleshooting

### Common Issues

1. **CUDA Out of Memory**:
   ```python
   # Use CPU or smaller model
   generator = ControllableTextGenerator(device="cpu")
   # or
   generator = ControllableTextGenerator(model_name="distilgpt2")
   ```

2. **Model Loading Errors**:
   ```bash
   # Clear cache and reinstall
   pip uninstall transformers
   pip install transformers --no-cache-dir
   ```

3. **Import Errors**:
   ```bash
   # Ensure src is in Python path
   export PYTHONPATH="${PYTHONPATH}:$(pwd)/src"
   ```

### Performance Optimization

1. **Use GPU acceleration**:
   ```python
   generator = ControllableTextGenerator(device="cuda")
   ```

2. **Enable model caching**:
   ```python
   # Models are automatically cached in ~/.cache/huggingface/
   ```

3. **Batch processing**:
   ```python
   # Use generate_batch for multiple prompts
   results = generator.generate_batch(prompts, control_attrs)
   ```

## Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

### Development Setup
```bash
# Install development dependencies
pip install -r requirements.txt
pip install pytest black flake8 mypy

# Run code formatting
black src/ tests/

# Run linting
flake8 src/ tests/

# Run type checking
mypy src/
```

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Acknowledgments

- [Hugging Face Transformers](https://github.com/huggingface/transformers) for the amazing transformer library
- [OpenAI GPT-2](https://github.com/openai/gpt-2) for the foundational model
- [Streamlit](https://streamlit.io/) for the web interface framework
- The open-source AI community for inspiration and tools

# Controllable-Text-Generation
