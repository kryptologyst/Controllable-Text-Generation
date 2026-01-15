"""
Core controllable text generation module.

This module provides the main ControllableTextGenerator class that enables
generation of text with control over various attributes like sentiment,
style, length, and topic.
"""

import logging
from typing import Dict, List, Optional, Union, Any
from dataclasses import dataclass
import torch
from transformers import (
    AutoTokenizer, 
    AutoModelForCausalLM, 
    pipeline,
    Pipeline
)
from datasets import Dataset
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


@dataclass
class GenerationConfig:
    """Configuration for text generation parameters."""
    max_length: int = 100
    min_length: int = 20
    temperature: float = 0.8
    top_p: float = 0.9
    top_k: int = 50
    num_return_sequences: int = 1
    do_sample: bool = True
    pad_token_id: Optional[int] = None
    eos_token_id: Optional[int] = None


@dataclass
class ControlAttributes:
    """Attributes to control in text generation."""
    sentiment: Optional[str] = None  # 'positive', 'negative', 'neutral'
    style: Optional[str] = None     # 'formal', 'casual', 'technical'
    length: Optional[str] = None    # 'short', 'medium', 'long'
    topic: Optional[str] = None     # topic keywords
    formality: Optional[str] = None # 'formal', 'informal'


class ControllableTextGenerator:
    """
    A modern controllable text generator using transformer models.
    
    This class provides methods to generate text with control over various
    attributes like sentiment, style, length, and topic using state-of-the-art
    language models.
    """
    
    def __init__(
        self, 
        model_name: str = "gpt2",
        device: Optional[str] = None,
        use_pipeline: bool = True
    ):
        """
        Initialize the controllable text generator.
        
        Args:
            model_name: Name of the Hugging Face model to use
            device: Device to run the model on ('cpu', 'cuda', 'mps')
            use_pipeline: Whether to use Hugging Face pipeline
        """
        self.model_name = model_name
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.use_pipeline = use_pipeline
        
        # Setup logging
        self.logger = logging.getLogger(__name__)
        
        # Initialize model and tokenizer
        self._load_model()
        
        # Initialize control mechanisms
        self._setup_control_mechanisms()
        
        self.logger.info(f"Initialized ControllableTextGenerator with model: {model_name}")
    
    def _load_model(self) -> None:
        """Load the model and tokenizer."""
        try:
            if self.use_pipeline:
                self.generator = pipeline(
                    "text-generation",
                    model=self.model_name,
                    device=0 if self.device == "cuda" else -1,
                    return_full_text=False
                )
            else:
                self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
                self.model = AutoModelForCausalLM.from_pretrained(self.model_name)
                
                # Set pad token if not exists
                if self.tokenizer.pad_token is None:
                    self.tokenizer.pad_token = self.tokenizer.eos_token
                
                self.model.to(self.device)
                
            self.logger.info(f"Successfully loaded model: {self.model_name}")
            
        except Exception as e:
            self.logger.error(f"Failed to load model {self.model_name}: {e}")
            raise
    
    def _setup_control_mechanisms(self) -> None:
        """Setup control mechanisms for different attributes."""
        # Sentiment control prompts
        self.sentiment_prompts = {
            "positive": "I feel very excited and optimistic about this. The future looks bright and full of possibilities.",
            "negative": "I feel disappointed and concerned about this situation. There are significant challenges ahead.",
            "neutral": "This is a factual observation about the current state of affairs."
        }
        
        # Style control prompts
        self.style_prompts = {
            "formal": "In accordance with established protocols and procedures, it is imperative to note that",
            "casual": "Hey, so here's the thing - I think we should probably",
            "technical": "From a technical perspective, the implementation requires careful consideration of"
        }
        
        # Length control templates
        self.length_templates = {
            "short": "Briefly:",
            "medium": "In summary:",
            "long": "To provide a comprehensive overview:"
        }
    
    def generate(
        self,
        prompt: str,
        control_attrs: ControlAttributes,
        config: GenerationConfig = GenerationConfig()
    ) -> List[Dict[str, Any]]:
        """
        Generate controlled text based on prompt and control attributes.
        
        Args:
            prompt: Input text prompt
            control_attrs: Attributes to control in generation
            config: Generation configuration
            
        Returns:
            List of generated text results
        """
        # Enhance prompt with control attributes
        enhanced_prompt = self._enhance_prompt_with_controls(prompt, control_attrs)
        
        # Generate text
        if self.use_pipeline:
            results = self.generator(
                enhanced_prompt,
                max_length=config.max_length,
                temperature=config.temperature,
                top_p=config.top_p,
                top_k=config.top_k,
                num_return_sequences=config.num_return_sequences,
                do_sample=config.do_sample,
                pad_token_id=self.tokenizer.pad_token_id if hasattr(self, 'tokenizer') else None,
                eos_token_id=self.tokenizer.eos_token_id if hasattr(self, 'tokenizer') else None
            )
        else:
            results = self._generate_with_model(enhanced_prompt, config)
        
        # Post-process results
        processed_results = self._post_process_results(results, control_attrs)
        
        return processed_results
    
    def _enhance_prompt_with_controls(
        self, 
        prompt: str, 
        control_attrs: ControlAttributes
    ) -> str:
        """Enhance prompt with control attributes."""
        enhanced_prompt = prompt
        
        # Add sentiment control
        if control_attrs.sentiment and control_attrs.sentiment in self.sentiment_prompts:
            sentiment_prompt = self.sentiment_prompts[control_attrs.sentiment]
            enhanced_prompt = f"{sentiment_prompt} {prompt}"
        
        # Add style control
        if control_attrs.style and control_attrs.style in self.style_prompts:
            style_prompt = self.style_prompts[control_attrs.style]
            enhanced_prompt = f"{style_prompt} {enhanced_prompt}"
        
        # Add length control
        if control_attrs.length and control_attrs.length in self.length_templates:
            length_template = self.length_templates[control_attrs.length]
            enhanced_prompt = f"{length_template} {enhanced_prompt}"
        
        # Add topic control
        if control_attrs.topic:
            enhanced_prompt = f"Regarding {control_attrs.topic}: {enhanced_prompt}"
        
        return enhanced_prompt
    
    def _generate_with_model(
        self, 
        prompt: str, 
        config: GenerationConfig
    ) -> List[Dict[str, Any]]:
        """Generate text using the loaded model directly."""
        inputs = self.tokenizer.encode(prompt, return_tensors="pt").to(self.device)
        
        with torch.no_grad():
            outputs = self.model.generate(
                inputs,
                max_length=config.max_length,
                min_length=config.min_length,
                temperature=config.temperature,
                top_p=config.top_p,
                top_k=config.top_k,
                num_return_sequences=config.num_return_sequences,
                do_sample=config.do_sample,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id
            )
        
        results = []
        for output in outputs:
            generated_text = self.tokenizer.decode(output, skip_special_tokens=True)
            results.append({"generated_text": generated_text})
        
        return results
    
    def _post_process_results(
        self, 
        results: List[Dict[str, Any]], 
        control_attrs: ControlAttributes
    ) -> List[Dict[str, Any]]:
        """Post-process generated results."""
        processed_results = []
        
        for result in results:
            generated_text = result["generated_text"]
            
            # Clean up the text
            generated_text = self._clean_text(generated_text)
            
            # Add metadata
            processed_result = {
                "generated_text": generated_text,
                "control_attributes": {
                    "sentiment": control_attrs.sentiment,
                    "style": control_attrs.style,
                    "length": control_attrs.length,
                    "topic": control_attrs.topic,
                    "formality": control_attrs.formality
                },
                "text_length": len(generated_text.split()),
                "model_name": self.model_name
            }
            
            processed_results.append(processed_result)
        
        return processed_results
    
    def _clean_text(self, text: str) -> str:
        """Clean and format generated text."""
        # Remove extra whitespace
        text = " ".join(text.split())
        
        # Ensure proper sentence endings
        if text and not text.endswith(('.', '!', '?')):
            text += "."
        
        return text
    
    def generate_batch(
        self,
        prompts: List[str],
        control_attrs: ControlAttributes,
        config: GenerationConfig = GenerationConfig()
    ) -> List[List[Dict[str, Any]]]:
        """
        Generate controlled text for multiple prompts.
        
        Args:
            prompts: List of input text prompts
            control_attrs: Attributes to control in generation
            config: Generation configuration
            
        Returns:
            List of results for each prompt
        """
        results = []
        for prompt in prompts:
            result = self.generate(prompt, control_attrs, config)
            results.append(result)
        
        return results
    
    def evaluate_generation_quality(
        self, 
        generated_texts: List[str], 
        reference_texts: Optional[List[str]] = None
    ) -> Dict[str, float]:
        """
        Evaluate the quality of generated texts.
        
        Args:
            generated_texts: List of generated texts
            reference_texts: Optional reference texts for comparison
            
        Returns:
            Dictionary of quality metrics
        """
        metrics = {}
        
        # Basic metrics
        avg_length = np.mean([len(text.split()) for text in generated_texts])
        metrics["average_length"] = avg_length
        
        # Diversity metrics
        if len(generated_texts) > 1:
            vectorizer = TfidfVectorizer(max_features=1000, stop_words='english')
            tfidf_matrix = vectorizer.fit_transform(generated_texts)
            similarity_matrix = cosine_similarity(tfidf_matrix)
            
            # Calculate diversity (1 - average similarity)
            diversity = 1 - np.mean(similarity_matrix[np.triu_indices_from(similarity_matrix, k=1)])
            metrics["diversity"] = diversity
        
        return metrics
