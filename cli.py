#!/usr/bin/env python3
"""
Command-line interface for controllable text generation.

This module provides a CLI for interacting with the controllable text
generation system from the command line.
"""

import argparse
import json
import sys
import os
from typing import List, Dict, Any
from pathlib import Path

# Add src to path for imports
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

from generator import ControllableTextGenerator, ControlAttributes, GenerationConfig
from dataset_generator import SyntheticDatasetGenerator
from config import ConfigManager, create_default_config_file


def setup_argparser() -> argparse.ArgumentParser:
    """Setup command line argument parser."""
    parser = argparse.ArgumentParser(
        description="Controllable Text Generation CLI",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Generate text with positive sentiment
  python cli.py generate "I love technology" --sentiment positive
  
  # Generate multiple sequences with custom parameters
  python cli.py generate "The future is bright" --sentiment positive --num-sequences 3 --temperature 0.9
  
  # Generate dataset
  python cli.py dataset --num-samples 1000 --output data/synthetic_dataset
  
  # Interactive mode
  python cli.py interactive
        """
    )
    
    subparsers = parser.add_subparsers(dest='command', help='Available commands')
    
    # Generate command
    generate_parser = subparsers.add_parser('generate', help='Generate controlled text')
    generate_parser.add_argument('prompt', help='Input prompt for text generation')
    generate_parser.add_argument('--model', default='gpt2', help='Model name (default: gpt2)')
    generate_parser.add_argument('--device', default='auto', help='Device to use (default: auto)')
    generate_parser.add_argument('--sentiment', choices=['positive', 'negative', 'neutral'], 
                                help='Control sentiment')
    generate_parser.add_argument('--style', choices=['formal', 'casual', 'technical'], 
                                help='Control style')
    generate_parser.add_argument('--length', choices=['short', 'medium', 'long'], 
                                help='Control length')
    generate_parser.add_argument('--topic', help='Control topic')
    generate_parser.add_argument('--formality', choices=['formal', 'informal'], 
                                help='Control formality')
    generate_parser.add_argument('--max-length', type=int, default=100, 
                                help='Maximum length (default: 100)')
    generate_parser.add_argument('--temperature', type=float, default=0.8, 
                                help='Temperature (default: 0.8)')
    generate_parser.add_argument('--top-p', type=float, default=0.9, 
                                help='Top-p (default: 0.9)')
    generate_parser.add_argument('--top-k', type=int, default=50, 
                                help='Top-k (default: 50)')
    generate_parser.add_argument('--num-sequences', type=int, default=1, 
                                help='Number of sequences (default: 1)')
    generate_parser.add_argument('--output', help='Output file path')
    generate_parser.add_argument('--format', choices=['text', 'json'], default='text', 
                                help='Output format (default: text)')
    
    # Dataset command
    dataset_parser = subparsers.add_parser('dataset', help='Generate synthetic dataset')
    dataset_parser.add_argument('--num-samples', type=int, default=1000, 
                              help='Number of samples (default: 1000)')
    dataset_parser.add_argument('--samples-per-combination', type=int, default=50, 
                              help='Samples per combination (default: 50)')
    dataset_parser.add_argument('--balanced', action='store_true', 
                              help='Generate balanced dataset')
    dataset_parser.add_argument('--output', required=True, help='Output directory')
    dataset_parser.add_argument('--seed', type=int, default=42, help='Random seed (default: 42)')
    
    # Interactive command
    interactive_parser = subparsers.add_parser('interactive', help='Interactive mode')
    interactive_parser.add_argument('--model', default='gpt2', help='Model name (default: gpt2)')
    interactive_parser.add_argument('--device', default='auto', help='Device to use (default: auto)')
    
    # Config command
    config_parser = subparsers.add_parser('config', help='Configuration management')
    config_parser.add_argument('--create-default', action='store_true', 
                              help='Create default configuration file')
    config_parser.add_argument('--show', action='store_true', help='Show current configuration')
    
    return parser


def generate_text(args) -> None:
    """Generate controlled text based on command line arguments."""
    print(f"Loading model: {args.model}")
    
    try:
        # Initialize generator
        generator = ControllableTextGenerator(
            model_name=args.model,
            device=args.device if args.device != 'auto' else None
        )
        
        # Create control attributes
        control_attrs = ControlAttributes(
            sentiment=args.sentiment,
            style=args.style,
            length=args.length,
            topic=args.topic,
            formality=args.formality
        )
        
        # Create generation config
        config = GenerationConfig(
            max_length=args.max_length,
            temperature=args.temperature,
            top_p=args.top_p,
            top_k=args.top_k,
            num_return_sequences=args.num_sequences
        )
        
        print(f"Generating text with prompt: '{args.prompt}'")
        print(f"Control attributes: {control_attrs}")
        
        # Generate text
        results = generator.generate(args.prompt, control_attrs, config)
        
        # Output results
        if args.format == 'json':
            output_data = {
                'prompt': args.prompt,
                'control_attributes': {
                    'sentiment': args.sentiment,
                    'style': args.style,
                    'length': args.length,
                    'topic': args.topic,
                    'formality': args.formality
                },
                'generation_config': {
                    'max_length': args.max_length,
                    'temperature': args.temperature,
                    'top_p': args.top_p,
                    'top_k': args.top_k,
                    'num_return_sequences': args.num_sequences
                },
                'results': results
            }
            
            output_text = json.dumps(output_data, indent=2)
        else:
            output_lines = []
            output_lines.append(f"Prompt: {args.prompt}")
            output_lines.append(f"Control Attributes: {control_attrs}")
            output_lines.append("=" * 50)
            
            for i, result in enumerate(results):
                output_lines.append(f"\nGenerated Text {i+1}:")
                output_lines.append(result['generated_text'])
                output_lines.append(f"Length: {result['text_length']} words")
                output_lines.append("-" * 30)
            
            output_text = "\n".join(output_lines)
        
        if args.output:
            with open(args.output, 'w') as f:
                f.write(output_text)
            print(f"Results saved to: {args.output}")
        else:
            print("\n" + "=" * 60)
            print(output_text)
            
    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)


def generate_dataset(args) -> None:
    """Generate synthetic dataset based on command line arguments."""
    print(f"Generating synthetic dataset...")
    
    try:
        # Initialize dataset generator
        dataset_generator = SyntheticDatasetGenerator(seed=args.seed)
        
        # Generate dataset
        if args.balanced:
            print("Generating balanced dataset...")
            dataset = dataset_generator.generate_balanced_dataset(
                samples_per_combination=args.samples_per_combination
            )
        else:
            print(f"Generating {args.num_samples} samples...")
            dataset = dataset_generator.generate_dataset(num_samples=args.num_samples)
        
        # Save dataset
        dataset_generator.save_dataset(dataset, args.output)
        
        # Show statistics
        stats = dataset_generator.get_dataset_stats(dataset)
        
        print(f"✅ Dataset generated successfully!")
        print(f"Total samples: {stats['total_samples']}")
        print(f"Average text length: {stats['average_text_length']:.1f} words")
        print(f"Unique topics: {stats['unique_topics']}")
        print(f"Dataset saved to: {args.output}")
        
        # Show distributions
        print("\nSentiment distribution:")
        for sentiment, count in stats['sentiment_distribution'].items():
            print(f"  {sentiment}: {count}")
        
        print("\nStyle distribution:")
        for style, count in stats['style_distribution'].items():
            print(f"  {style}: {count}")
            
    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)


def interactive_mode(args) -> None:
    """Run interactive mode."""
    print("🤖 Controllable Text Generation - Interactive Mode")
    print("Type 'help' for commands, 'quit' to exit")
    
    try:
        # Initialize generator
        generator = ControllableTextGenerator(
            model_name=args.model,
            device=args.device if args.device != 'auto' else None
        )
        print(f"✅ Model {args.model} loaded successfully!")
        
        while True:
            try:
                command = input("\n> ").strip()
                
                if command.lower() in ['quit', 'exit', 'q']:
                    print("Goodbye!")
                    break
                elif command.lower() == 'help':
                    print_help()
                elif command.lower().startswith('generate'):
                    handle_generate_command(command, generator)
                elif command.lower().startswith('config'):
                    handle_config_command(command)
                else:
                    print("Unknown command. Type 'help' for available commands.")
                    
            except KeyboardInterrupt:
                print("\nGoodbye!")
                break
            except Exception as e:
                print(f"Error: {e}")
                
    except Exception as e:
        print(f"Error initializing generator: {e}", file=sys.stderr)
        sys.exit(1)


def print_help() -> None:
    """Print help information for interactive mode."""
    help_text = """
Available commands:
  generate <prompt> [options]  - Generate controlled text
    Options:
      --sentiment <positive|negative|neutral>
      --style <formal|casual|technical>
      --length <short|medium|long>
      --topic <topic>
      --formality <formal|informal>
      --max-length <number>
      --temperature <number>
      --num-sequences <number>
  
  config show                  - Show current configuration
  config create-default       - Create default configuration file
  
  help                        - Show this help message
  quit                        - Exit the program

Examples:
  generate "I love technology" --sentiment positive
  generate "The weather is nice" --style formal --length medium
  generate "Science is amazing" --topic science --temperature 0.9
    """
    print(help_text)


def handle_generate_command(command: str, generator: ControllableTextGenerator) -> None:
    """Handle generate command in interactive mode."""
    parts = command.split()
    if len(parts) < 2:
        print("Usage: generate <prompt> [options]")
        return
    
    # Extract prompt (everything after 'generate' until first '--')
    prompt_parts = []
    options = {}
    
    i = 1
    while i < len(parts):
        if parts[i].startswith('--'):
            if i + 1 < len(parts):
                options[parts[i][2:]] = parts[i + 1]
                i += 2
            else:
                i += 1
        else:
            prompt_parts.append(parts[i])
            i += 1
    
    prompt = ' '.join(prompt_parts)
    
    # Create control attributes
    control_attrs = ControlAttributes(
        sentiment=options.get('sentiment'),
        style=options.get('style'),
        length=options.get('length'),
        topic=options.get('topic'),
        formality=options.get('formality')
    )
    
    # Create generation config
    config = GenerationConfig(
        max_length=int(options.get('max-length', 100)),
        temperature=float(options.get('temperature', 0.8)),
        num_return_sequences=int(options.get('num-sequences', 1))
    )
    
    print(f"Generating text with prompt: '{prompt}'")
    print(f"Control attributes: {control_attrs}")
    
    # Generate text
    results = generator.generate(prompt, control_attrs, config)
    
    # Display results
    print("\n" + "=" * 60)
    for i, result in enumerate(results):
        print(f"\nGenerated Text {i+1}:")
        print(result['generated_text'])
        print(f"Length: {result['text_length']} words")
        print("-" * 30)


def handle_config_command(command: str) -> None:
    """Handle config command in interactive mode."""
    parts = command.split()
    if len(parts) < 2:
        print("Usage: config <show|create-default>")
        return
    
    if parts[1] == 'show':
        try:
            config_manager = ConfigManager()
            print("Current configuration:")
            print(f"Model: {config_manager.get_model_config().model_name}")
            print(f"Device: {config_manager.get_model_config().device}")
            print(f"Max length: {config_manager.get_model_config().max_length}")
            print(f"Temperature: {config_manager.get_model_config().temperature}")
        except Exception as e:
            print(f"Error loading config: {e}")
    elif parts[1] == 'create-default':
        try:
            create_default_config_file()
            print("Default configuration file created: config/config.yaml")
        except Exception as e:
            print(f"Error creating config: {e}")
    else:
        print("Unknown config command. Use 'show' or 'create-default'")


def handle_config_command_cli(args) -> None:
    """Handle config command from command line."""
    if args.create_default:
        try:
            create_default_config_file()
            print("Default configuration file created: config/config.yaml")
        except Exception as e:
            print(f"Error creating config: {e}", file=sys.stderr)
            sys.exit(1)
    elif args.show:
        try:
            config_manager = ConfigManager()
            print("Current configuration:")
            print(f"Model: {config_manager.get_model_config().model_name}")
            print(f"Device: {config_manager.get_model_config().device}")
            print(f"Max length: {config_manager.get_model_config().max_length}")
            print(f"Temperature: {config_manager.get_model_config().temperature}")
        except Exception as e:
            print(f"Error loading config: {e}", file=sys.stderr)
            sys.exit(1)


def main():
    """Main CLI entry point."""
    parser = setup_argparser()
    args = parser.parse_args()
    
    if not args.command:
        parser.print_help()
        return
    
    if args.command == 'generate':
        generate_text(args)
    elif args.command == 'dataset':
        generate_dataset(args)
    elif args.command == 'interactive':
        interactive_mode(args)
    elif args.command == 'config':
        handle_config_command_cli(args)
    else:
        parser.print_help()


if __name__ == '__main__':
    main()
