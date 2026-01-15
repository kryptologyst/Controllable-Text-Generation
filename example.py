#!/usr/bin/env python3
"""
Example script demonstrating controllable text generation.

This script shows how to use the controllable text generation system
with various control attributes and configurations.
"""

import sys
import os
from pathlib import Path

# Add src to path for imports
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from generator import ControllableTextGenerator, ControlAttributes, GenerationConfig
from dataset_generator import SyntheticDatasetGenerator


def main():
    """Main example function."""
    print("🤖 Controllable Text Generation - Example Script")
    print("=" * 60)
    
    # Initialize the generator
    print("Loading GPT-2 model...")
    try:
        generator = ControllableTextGenerator(model_name="gpt2")
        print("✅ Model loaded successfully!")
    except Exception as e:
        print(f"❌ Error loading model: {e}")
        return
    
    print("\n" + "=" * 60)
    
    # Example 1: Sentiment Control
    print("📝 Example 1: Sentiment Control")
    print("-" * 30)
    
    prompt = "The weather today is"
    
    # Positive sentiment
    positive_attrs = ControlAttributes(sentiment="positive")
    positive_results = generator.generate(prompt, positive_attrs)
    print(f"Positive: {positive_results[0]['generated_text']}")
    
    # Negative sentiment
    negative_attrs = ControlAttributes(sentiment="negative")
    negative_results = generator.generate(prompt, negative_attrs)
    print(f"Negative: {negative_results[0]['generated_text']}")
    
    # Neutral sentiment
    neutral_attrs = ControlAttributes(sentiment="neutral")
    neutral_results = generator.generate(prompt, neutral_attrs)
    print(f"Neutral: {neutral_results[0]['generated_text']}")
    
    print("\n" + "=" * 60)
    
    # Example 2: Style Control
    print("📝 Example 2: Style Control")
    print("-" * 30)
    
    prompt = "I think we should implement this feature"
    
    # Formal style
    formal_attrs = ControlAttributes(style="formal")
    formal_results = generator.generate(prompt, formal_attrs)
    print(f"Formal: {formal_results[0]['generated_text']}")
    
    # Casual style
    casual_attrs = ControlAttributes(style="casual")
    casual_results = generator.generate(prompt, casual_attrs)
    print(f"Casual: {casual_results[0]['generated_text']}")
    
    # Technical style
    technical_attrs = ControlAttributes(style="technical")
    technical_results = generator.generate(prompt, technical_attrs)
    print(f"Technical: {technical_results[0]['generated_text']}")
    
    print("\n" + "=" * 60)
    
    # Example 3: Multi-Attribute Control
    print("📝 Example 3: Multi-Attribute Control")
    print("-" * 30)
    
    prompt = "The future of artificial intelligence"
    
    complex_attrs = ControlAttributes(
        sentiment="positive",
        style="technical",
        length="long",
        topic="artificial intelligence",
        formality="formal"
    )
    
    config = GenerationConfig(
        max_length=150,
        temperature=0.7,
        num_return_sequences=2
    )
    
    complex_results = generator.generate(prompt, complex_attrs, config)
    
    for i, result in enumerate(complex_results):
        print(f"Result {i+1}: {result['generated_text']}")
        print(f"Length: {result['text_length']} words")
        print(f"Attributes: {result['control_attributes']}")
        print("-" * 20)
    
    print("\n" + "=" * 60)
    
    # Example 4: Batch Generation
    print("📝 Example 4: Batch Generation")
    print("-" * 30)
    
    prompts = [
        "I love technology",
        "Science is amazing",
        "Business is challenging"
    ]
    
    batch_attrs = ControlAttributes(sentiment="positive")
    batch_config = GenerationConfig(num_return_sequences=1)
    
    batch_results = generator.generate_batch(prompts, batch_attrs, batch_config)
    
    for i, (prompt, results) in enumerate(zip(prompts, batch_results)):
        print(f"Prompt {i+1}: {prompt}")
        print(f"Generated: {results[0]['generated_text']}")
        print("-" * 20)
    
    print("\n" + "=" * 60)
    
    # Example 5: Quality Evaluation
    print("📝 Example 5: Quality Evaluation")
    print("-" * 30)
    
    # Generate multiple texts for evaluation
    eval_prompts = [
        "Technology is advancing rapidly",
        "The future looks promising",
        "Innovation drives progress"
    ]
    
    eval_texts = []
    for prompt in eval_prompts:
        result = generator.generate(prompt, ControlAttributes(sentiment="positive"))
        eval_texts.append(result[0]['generated_text'])
    
    # Evaluate quality
    metrics = generator.evaluate_generation_quality(eval_texts)
    
    print("Quality Metrics:")
    print(f"Average length: {metrics['average_length']:.1f} words")
    if 'diversity' in metrics:
        print(f"Diversity score: {metrics['diversity']:.3f}")
    
    print("\n" + "=" * 60)
    
    # Example 6: Synthetic Dataset Generation
    print("📝 Example 6: Synthetic Dataset Generation")
    print("-" * 30)
    
    print("Generating synthetic dataset...")
    dataset_generator = SyntheticDatasetGenerator(seed=42)
    dataset = dataset_generator.generate_dataset(num_samples=20)
    
    print(f"✅ Generated dataset with {len(dataset)} samples")
    
    # Show dataset statistics
    stats = dataset_generator.get_dataset_stats(dataset)
    print(f"Average text length: {stats['average_text_length']:.1f} words")
    print(f"Unique topics: {stats['unique_topics']}")
    
    # Show sample from dataset
    sample = dataset[0]
    print(f"\nSample from dataset:")
    print(f"Text: {sample['text']}")
    print(f"Sentiment: {sample['sentiment']}")
    print(f"Style: {sample['style']}")
    print(f"Length: {sample['length']}")
    print(f"Topic: {sample['topic']}")
    
    print("\n" + "=" * 60)
    print("🎉 All examples completed successfully!")
    print("\nTo run the web interface, use:")
    print("streamlit run web_app/app.py")
    print("\nTo use the CLI, try:")
    print("python cli.py interactive")


if __name__ == "__main__":
    main()
