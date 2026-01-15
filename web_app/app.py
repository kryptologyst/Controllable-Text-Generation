"""
Streamlit web interface for controllable text generation.

This module provides a user-friendly web interface for interacting with
the controllable text generation system.
"""

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from typing import List, Dict, Any
import json
import sys
import os

# Add src to path for imports
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

from generator import ControllableTextGenerator, ControlAttributes, GenerationConfig
from dataset_generator import SyntheticDatasetGenerator
from config import ConfigManager, create_default_config_file


def main():
    """Main Streamlit application."""
    st.set_page_config(
        page_title="Controllable Text Generation",
        page_icon="🤖",
        layout="wide",
        initial_sidebar_state="expanded"
    )
    
    st.title("🤖 Controllable Text Generation")
    st.markdown("Generate text with control over sentiment, style, length, and topic using state-of-the-art transformer models.")
    
    # Initialize session state
    if 'generator' not in st.session_state:
        st.session_state.generator = None
    if 'dataset_generator' not in st.session_state:
        st.session_state.dataset_generator = SyntheticDatasetGenerator()
    if 'generated_texts' not in st.session_state:
        st.session_state.generated_texts = []
    
    # Sidebar for configuration
    with st.sidebar:
        st.header("⚙️ Configuration")
        
        # Model selection
        model_name = st.selectbox(
            "Model",
            ["gpt2", "gpt2-medium", "gpt2-large", "distilgpt2"],
            help="Select the transformer model to use for text generation"
        )
        
        # Device selection
        device = st.selectbox(
            "Device",
            ["auto", "cpu", "cuda"],
            help="Select the device to run the model on"
        )
        
        # Initialize generator button
        if st.button("🚀 Initialize Generator"):
            with st.spinner("Loading model..."):
                try:
                    st.session_state.generator = ControllableTextGenerator(
                        model_name=model_name,
                        device=device if device != "auto" else None
                    )
                    st.success(f"✅ Model {model_name} loaded successfully!")
                except Exception as e:
                    st.error(f"❌ Error loading model: {str(e)}")
    
    # Main content area
    if st.session_state.generator is None:
        st.warning("⚠️ Please initialize the generator from the sidebar first.")
        st.markdown("""
        ### Getting Started
        
        1. **Select a Model**: Choose from available transformer models
        2. **Choose Device**: Select CPU or GPU (if available)
        3. **Initialize**: Click the "Initialize Generator" button
        4. **Generate Text**: Use the controls below to generate controlled text
        
        ### Available Models
        - **GPT-2**: Fast and efficient for most use cases
        - **GPT-2 Medium**: Better quality, slightly slower
        - **GPT-2 Large**: Highest quality, requires more resources
        - **DistilGPT-2**: Lightweight version of GPT-2
        """)
    else:
        # Text generation interface
        st.header("📝 Text Generation")
        
        col1, col2 = st.columns([2, 1])
        
        with col1:
            # Input prompt
            prompt = st.text_area(
                "Enter your prompt:",
                value="I feel very excited about the future of technology. The possibilities are endless and full of potential.",
                height=100,
                help="Enter the text prompt that will be used as a starting point for generation"
            )
        
        with col2:
            # Control attributes
            st.subheader("🎛️ Control Attributes")
            
            sentiment = st.selectbox(
                "Sentiment",
                ["None", "positive", "negative", "neutral"],
                help="Control the emotional tone of the generated text"
            )
            
            style = st.selectbox(
                "Style",
                ["None", "formal", "casual", "technical"],
                help="Control the writing style of the generated text"
            )
            
            length = st.selectbox(
                "Length",
                ["None", "short", "medium", "long"],
                help="Control the length of the generated text"
            )
            
            topic = st.text_input(
                "Topic",
                placeholder="e.g., technology, science, business",
                help="Specify a topic to focus the generation on"
            )
            
            formality = st.selectbox(
                "Formality",
                ["None", "formal", "informal"],
                help="Control the formality level of the generated text"
            )
        
        # Generation parameters
        st.subheader("🔧 Generation Parameters")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            max_length = st.slider("Max Length", 20, 200, 100)
            temperature = st.slider("Temperature", 0.1, 2.0, 0.8, 0.1)
        
        with col2:
            top_p = st.slider("Top-p", 0.1, 1.0, 0.9, 0.05)
            top_k = st.slider("Top-k", 1, 100, 50)
        
        with col3:
            num_sequences = st.slider("Number of Sequences", 1, 5, 1)
            do_sample = st.checkbox("Enable Sampling", value=True)
        
        # Generate button
        if st.button("🎯 Generate Text", type="primary"):
            if prompt.strip():
                # Create control attributes
                control_attrs = ControlAttributes(
                    sentiment=sentiment if sentiment != "None" else None,
                    style=style if style != "None" else None,
                    length=length if length != "None" else None,
                    topic=topic if topic.strip() else None,
                    formality=formality if formality != "None" else None
                )
                
                # Create generation config
                config = GenerationConfig(
                    max_length=max_length,
                    temperature=temperature,
                    top_p=top_p,
                    top_k=top_k,
                    num_return_sequences=num_sequences,
                    do_sample=do_sample
                )
                
                # Generate text
                with st.spinner("Generating text..."):
                    try:
                        results = st.session_state.generator.generate(
                            prompt, control_attrs, config
                        )
                        
                        # Store results
                        st.session_state.generated_texts.extend(results)
                        
                        # Display results
                        st.success("✅ Text generated successfully!")
                        
                        for i, result in enumerate(results):
                            with st.expander(f"Generated Text {i+1}", expanded=True):
                                st.write(result["generated_text"])
                                
                                # Show metadata
                                st.markdown("**Control Attributes:**")
                                metadata = result["control_attributes"]
                                for key, value in metadata.items():
                                    if value is not None:
                                        st.write(f"- {key.title()}: {value}")
                                
                                st.write(f"**Text Length:** {result['text_length']} words")
                                st.write(f"**Model:** {result['model_name']}")
                    except Exception as e:
                        st.error(f"❌ Error generating text: {str(e)}")
            else:
                st.warning("⚠️ Please enter a prompt.")
        
        # Dataset generation section
        st.header("📊 Dataset Generation")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("Generate Synthetic Dataset")
            
            num_samples = st.number_input(
                "Number of Samples",
                min_value=10,
                max_value=10000,
                value=1000,
                step=10
            )
            
            if st.button("🔄 Generate Dataset"):
                with st.spinner("Generating synthetic dataset..."):
                    try:
                        dataset = st.session_state.dataset_generator.generate_dataset(
                            num_samples=num_samples
                        )
                        
                        # Display dataset info
                        st.success(f"✅ Generated dataset with {len(dataset)} samples!")
                        
                        # Show sample
                        sample_df = dataset.to_pandas().head(10)
                        st.dataframe(sample_df)
                        
                        # Dataset statistics
                        stats = st.session_state.dataset_generator.get_dataset_stats(dataset)
                        
                        st.subheader("📈 Dataset Statistics")
                        
                        # Create visualizations
                        col1, col2 = st.columns(2)
                        
                        with col1:
                            # Sentiment distribution
                            sentiment_df = pd.DataFrame(
                                list(stats["sentiment_distribution"].items()),
                                columns=["Sentiment", "Count"]
                            )
                            fig_sentiment = px.pie(
                                sentiment_df, 
                                values="Count", 
                                names="Sentiment",
                                title="Sentiment Distribution"
                            )
                            st.plotly_chart(fig_sentiment, use_container_width=True)
                        
                        with col2:
                            # Style distribution
                            style_df = pd.DataFrame(
                                list(stats["style_distribution"].items()),
                                columns=["Style", "Count"]
                            )
                            fig_style = px.bar(
                                style_df,
                                x="Style",
                                y="Count",
                                title="Style Distribution"
                            )
                            st.plotly_chart(fig_style, use_container_width=True)
                        
                        # Additional stats
                        st.metric("Average Text Length", f"{stats['average_text_length']:.1f} words")
                        st.metric("Unique Topics", stats["unique_topics"])
                        
                    except Exception as e:
                        st.error(f"❌ Error generating dataset: {str(e)}")
        
        with col2:
            st.subheader("Dataset Analysis")
            
            if st.session_state.generated_texts:
                st.write(f"**Generated Texts:** {len(st.session_state.generated_texts)}")
                
                # Analyze generated texts
                if st.button("📊 Analyze Generated Texts"):
                    texts = [result["generated_text"] for result in st.session_state.generated_texts]
                    
                    # Quality metrics
                    metrics = st.session_state.generator.evaluate_generation_quality(texts)
                    
                    st.subheader("Quality Metrics")
                    
                    col1, col2 = st.columns(2)
                    
                    with col1:
                        st.metric("Average Length", f"{metrics['average_length']:.1f} words")
                    
                    with col2:
                        if "diversity" in metrics:
                            st.metric("Diversity Score", f"{metrics['diversity']:.3f}")
                    
                    # Text length distribution
                    lengths = [len(text.split()) for text in texts]
                    fig_length = px.histogram(
                        x=lengths,
                        title="Generated Text Length Distribution",
                        labels={"x": "Word Count", "y": "Frequency"}
                    )
                    st.plotly_chart(fig_length, use_container_width=True)
            else:
                st.info("No generated texts to analyze yet. Generate some text first!")
        
        # Export functionality
        if st.session_state.generated_texts:
            st.header("💾 Export Results")
            
            col1, col2 = st.columns(2)
            
            with col1:
                if st.button("📄 Export as JSON"):
                    json_data = json.dumps(st.session_state.generated_texts, indent=2)
                    st.download_button(
                        label="Download JSON",
                        data=json_data,
                        file_name="generated_texts.json",
                        mime="application/json"
                    )
            
            with col2:
                if st.button("📊 Export as CSV"):
                    df = pd.DataFrame(st.session_state.generated_texts)
                    csv_data = df.to_csv(index=False)
                    st.download_button(
                        label="Download CSV",
                        data=csv_data,
                        file_name="generated_texts.csv",
                        mime="text/csv"
                    )
        
        # Clear results
        if st.session_state.generated_texts:
            if st.button("🗑️ Clear All Results"):
                st.session_state.generated_texts = []
                st.rerun()


if __name__ == "__main__":
    main()
