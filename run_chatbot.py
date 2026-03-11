#!/usr/bin/env python3
"""
Simple launcher script for the LLaDA Chatbot
"""

import sys
import os

def main():
    """Main function to run the LLaDA chatbot"""
    print("🚀 Starting LLaDA Chatbot...")
    print("=" * 50)
    
    # Check if we're in the right environment
    try:
        import torch
        import transformers
        import gradio
        print("✅ All required packages are available")
    except ImportError as e:
        print(f"❌ Missing required package: {e}")
        print("Please make sure you're in the ladda2 conda environment and have installed the requirements.")
        print("Run: conda activate ladda2 && pip install -r requirements.txt")
        sys.exit(1)
    
    # Import and run the chatbot
    try:
        from llada_chatbot import create_chatbot_interface
        
        print("📦 Loading LLaDA model...")
        print("This may take a few minutes on first run...")
        print("=" * 50)
        
        interface = create_chatbot_interface()
        interface.launch(
            server_name="0.0.0.0",
            server_port=7860,
            share=False,
            show_error=True,
            quiet=False
        )
        
    except Exception as e:
        print(f"❌ Error starting chatbot: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()
