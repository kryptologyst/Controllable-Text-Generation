"""
Synthetic dataset generator for controllable text generation.

This module provides functionality to create synthetic datasets for training
and evaluating controllable text generation models.
"""

import json
import random
from typing import List, Dict, Any, Optional
from dataclasses import dataclass, asdict
from datasets import Dataset
import pandas as pd


@dataclass
class TextSample:
    """A single text sample with control attributes."""
    text: str
    sentiment: str
    style: str
    length: str
    topic: str
    formality: str


class SyntheticDatasetGenerator:
    """
    Generator for synthetic datasets for controllable text generation.
    
    This class creates diverse synthetic text samples with various control
    attributes for training and evaluation purposes.
    """
    
    def __init__(self, seed: int = 42):
        """
        Initialize the synthetic dataset generator.
        
        Args:
            seed: Random seed for reproducibility
        """
        random.seed(seed)
        
        # Define control attribute options
        self.sentiments = ["positive", "negative", "neutral"]
        self.styles = ["formal", "casual", "technical"]
        self.lengths = ["short", "medium", "long"]
        self.topics = [
            "technology", "science", "business", "health", "education",
            "environment", "politics", "entertainment", "sports", "travel"
        ]
        self.formalities = ["formal", "informal"]
        
        # Template sentences for different combinations
        self._setup_templates()
    
    def _setup_templates(self) -> None:
        """Setup sentence templates for different attribute combinations."""
        self.templates = {
            "positive": {
                "formal": [
                    "The implementation demonstrates exceptional quality and innovation.",
                    "This approach represents a significant advancement in the field.",
                    "The results indicate substantial improvement and promising outcomes."
                ],
                "casual": [
                    "This is really awesome and I'm super excited about it!",
                    "I love how this turned out - it's amazing!",
                    "This is fantastic and I can't wait to see more!"
                ],
                "technical": [
                    "The algorithm exhibits superior performance metrics and efficiency.",
                    "This methodology demonstrates enhanced computational capabilities.",
                    "The system architecture provides robust scalability and reliability."
                ]
            },
            "negative": {
                "formal": [
                    "The implementation reveals significant deficiencies and limitations.",
                    "This approach presents considerable challenges and obstacles.",
                    "The results indicate substantial concerns and areas for improvement."
                ],
                "casual": [
                    "This is pretty disappointing and I'm not happy with it.",
                    "I'm not impressed with how this turned out.",
                    "This is frustrating and I hope it gets better soon."
                ],
                "technical": [
                    "The algorithm demonstrates suboptimal performance and inefficiency.",
                    "This methodology reveals computational bottlenecks and limitations.",
                    "The system architecture lacks scalability and reliability features."
                ]
            },
            "neutral": {
                "formal": [
                    "The implementation follows standard procedures and protocols.",
                    "This approach adheres to established methodologies and practices.",
                    "The results provide objective data and factual information."
                ],
                "casual": [
                    "This is okay, nothing too exciting but it works.",
                    "It's fine, I guess - does what it needs to do.",
                    "This is pretty standard, nothing special but not bad."
                ],
                "technical": [
                    "The algorithm operates within expected parameters and specifications.",
                    "This methodology follows conventional approaches and standards.",
                    "The system architecture meets basic requirements and functionality."
                ]
            }
        }
        
        # Topic-specific extensions
        self.topic_extensions = {
            "technology": "in the realm of digital innovation and technological advancement",
            "science": "within the scientific community and research methodologies",
            "business": "in the corporate environment and commercial applications",
            "health": "in healthcare systems and medical practice",
            "education": "in educational institutions and learning environments",
            "environment": "in environmental conservation and sustainability efforts",
            "politics": "in political discourse and governance structures",
            "entertainment": "in the entertainment industry and media landscape",
            "sports": "in athletic competition and sports management",
            "travel": "in tourism and travel industry developments"
        }
    
    def generate_sample(self, topic: Optional[str] = None) -> TextSample:
        """
        Generate a single synthetic text sample.
        
        Args:
            topic: Optional specific topic to generate for
            
        Returns:
            TextSample with generated text and control attributes
        """
        # Randomly select control attributes
        sentiment = random.choice(self.sentiments)
        style = random.choice(self.styles)
        length = random.choice(self.lengths)
        formality = random.choice(self.formalities)
        
        if topic is None:
            topic = random.choice(self.topics)
        
        # Generate base text
        base_text = random.choice(self.templates[sentiment][style])
        
        # Add topic-specific content
        if topic in self.topic_extensions:
            topic_extension = self.topic_extensions[topic]
            base_text = f"{base_text} {topic_extension}"
        
        # Adjust length based on control attribute
        text = self._adjust_length(base_text, length)
        
        return TextSample(
            text=text,
            sentiment=sentiment,
            style=style,
            length=length,
            topic=topic,
            formality=formality
        )
    
    def _adjust_length(self, text: str, length: str) -> str:
        """
        Adjust text length based on control attribute.
        
        Args:
            text: Base text
            length: Desired length ('short', 'medium', 'long')
            
        Returns:
            Adjusted text
        """
        word_count = len(text.split())
        
        if length == "short" and word_count > 10:
            # Truncate to shorter version
            words = text.split()[:8]
            text = " ".join(words) + "."
        elif length == "medium" and word_count < 15:
            # Extend to medium length
            extensions = [
                "This represents a significant development in the field.",
                "The implications of this are far-reaching and important.",
                "This approach has been validated through extensive testing."
            ]
            text = f"{text} {random.choice(extensions)}"
        elif length == "long" and word_count < 25:
            # Extend to longer version
            extensions = [
                "This represents a significant development in the field with far-reaching implications.",
                "The comprehensive analysis reveals multiple dimensions of this complex issue.",
                "This approach has been validated through extensive testing and peer review processes."
            ]
            text = f"{text} {random.choice(extensions)}"
        
        return text
    
    def generate_dataset(
        self, 
        num_samples: int = 1000,
        topics: Optional[List[str]] = None
    ) -> Dataset:
        """
        Generate a synthetic dataset.
        
        Args:
            num_samples: Number of samples to generate
            topics: Optional list of specific topics to include
            
        Returns:
            Hugging Face Dataset with generated samples
        """
        samples = []
        
        for i in range(num_samples):
            topic = random.choice(topics) if topics else None
            sample = self.generate_sample(topic)
            samples.append(asdict(sample))
        
        # Convert to DataFrame then Dataset
        df = pd.DataFrame(samples)
        dataset = Dataset.from_pandas(df)
        
        return dataset
    
    def generate_balanced_dataset(
        self, 
        samples_per_combination: int = 50
    ) -> Dataset:
        """
        Generate a balanced dataset with equal representation of all combinations.
        
        Args:
            samples_per_combination: Number of samples per attribute combination
            
        Returns:
            Balanced Hugging Face Dataset
        """
        samples = []
        
        # Generate samples for each combination
        for sentiment in self.sentiments:
            for style in self.styles:
                for length in self.lengths:
                    for topic in self.topics:
                        for formality in self.formalities:
                            for _ in range(samples_per_combination):
                                sample = TextSample(
                                    text=self._generate_for_combination(
                                        sentiment, style, length, topic, formality
                                    ),
                                    sentiment=sentiment,
                                    style=style,
                                    length=length,
                                    topic=topic,
                                    formality=formality
                                )
                                samples.append(asdict(sample))
        
        # Convert to DataFrame then Dataset
        df = pd.DataFrame(samples)
        dataset = Dataset.from_pandas(df)
        
        return dataset
    
    def _generate_for_combination(
        self, 
        sentiment: str, 
        style: str, 
        length: str, 
        topic: str, 
        formality: str
    ) -> str:
        """Generate text for a specific combination of attributes."""
        base_text = random.choice(self.templates[sentiment][style])
        
        # Add topic-specific content
        if topic in self.topic_extensions:
            topic_extension = self.topic_extensions[topic]
            base_text = f"{base_text} {topic_extension}"
        
        # Adjust length
        text = self._adjust_length(base_text, length)
        
        return text
    
    def save_dataset(self, dataset: Dataset, filepath: str) -> None:
        """
        Save dataset to file.
        
        Args:
            dataset: Dataset to save
            filepath: Path to save the dataset
        """
        dataset.save_to_disk(filepath)
    
    def load_dataset(self, filepath: str) -> Dataset:
        """
        Load dataset from file.
        
        Args:
            filepath: Path to load the dataset from
            
        Returns:
            Loaded Dataset
        """
        return Dataset.load_from_disk(filepath)
    
    def get_dataset_stats(self, dataset: Dataset) -> Dict[str, Any]:
        """
        Get statistics about the dataset.
        
        Args:
            dataset: Dataset to analyze
            
        Returns:
            Dictionary of dataset statistics
        """
        df = dataset.to_pandas()
        
        stats = {
            "total_samples": len(df),
            "sentiment_distribution": df["sentiment"].value_counts().to_dict(),
            "style_distribution": df["style"].value_counts().to_dict(),
            "length_distribution": df["length"].value_counts().to_dict(),
            "topic_distribution": df["topic"].value_counts().to_dict(),
            "formality_distribution": df["formality"].value_counts().to_dict(),
            "average_text_length": df["text"].str.split().str.len().mean(),
            "unique_topics": df["topic"].nunique()
        }
        
        return stats
