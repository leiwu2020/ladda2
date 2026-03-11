#!/usr/bin/env python3
"""
LLaDA Chatbot - A Gradio-based chatbot using LLaDA (Large Language Diffusion Models)
Based on the official LLaDA implementation: https://github.com/ML-GSAI/LLaDA
"""

import gradio as gr
import torch
from transformers import AutoModel, AutoTokenizer
import warnings
warnings.filterwarnings("ignore")

class LLaDAChatbot:
    def __init__(self, model_name="ML-GSAI/LLaDA-8B-Instruct"):
        """
        Initialize the LLaDA chatbot
        
        Args:
            model_name (str): Hugging Face model name for LLaDA
        """
        self.model_name = model_name
        self.model = None
        self.tokenizer = None
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"Using device: {self.device}")
        
    def load_model(self):
        """Load the LLaDA model and tokenizer"""
        try:
            print("Loading LLaDA model and tokenizer...")
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            self.model = AutoModel.from_pretrained(
                self.model_name,
                torch_dtype=torch.float16 if self.device == "cuda" else torch.float32,
                device_map="auto" if self.device == "cuda" else None
            )
            
            if self.device == "cpu":
                self.model = self.model.to(self.device)
                
            self.model.eval()
            print("Model loaded successfully!")
            return True
        except Exception as e:
            print(f"Error loading model: {e}")
            return False
    
    def generate_response(self, message, history, max_length=512, temperature=0.7, top_p=0.9):
        """
        Generate a response using LLaDA model
        
        Args:
            message (str): User input message
            history (list): Chat history
            max_length (int): Maximum response length
            temperature (float): Sampling temperature
            top_p (float): Top-p sampling parameter
            
        Returns:
            str: Generated response
        """
        if self.model is None or self.tokenizer is None:
            return "Model not loaded. Please wait for the model to load."
        
        try:
            # Format the conversation
            conversation = ""
            for human, assistant in history:
                conversation += f"Human: {human}\nAssistant: {assistant}\n"
            conversation += f"Human: {message}\nAssistant:"
            
            # Tokenize input
            inputs = self.tokenizer(conversation, return_tensors="pt", truncation=True, max_length=2048)
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            
            # Generate response
            with torch.no_grad():
                outputs = self.model.generate(
                    **inputs,
                    max_length=inputs['input_ids'].shape[1] + max_length,
                    temperature=temperature,
                    top_p=top_p,
                    do_sample=True,
                    pad_token_id=self.tokenizer.eos_token_id,
                    eos_token_id=self.tokenizer.eos_token_id,
                    repetition_penalty=1.1
                )
            
            # Decode response
            response = self.tokenizer.decode(outputs[0][inputs['input_ids'].shape[1]:], skip_special_tokens=True)
            
            # Clean up response
            response = response.strip()
            if response.startswith("Assistant:"):
                response = response[10:].strip()
            
            return response
            
        except Exception as e:
            return f"Error generating response: {str(e)}"

def create_chatbot_interface():
    """Create the Gradio chatbot interface"""
    
    # Initialize chatbot
    chatbot = LLaDAChatbot()
    
    # Load model
    model_loaded = chatbot.load_model()
    
    # Create Gradio interface
    with gr.Blocks(
        title="LLaDA Chatbot",
        theme=gr.themes.Soft(),
        css="""
        .gradio-container {
            max-width: 800px !important;
            margin: auto !important;
        }
        .chat-message {
            padding: 10px;
            margin: 5px 0;
            border-radius: 10px;
        }
        .user-message {
            background-color: #e3f2fd;
            margin-left: 20%;
        }
        .bot-message {
            background-color: #f5f5f5;
            margin-right: 20%;
        }
        """
    ) as interface:
        
        gr.Markdown(
            """
            # 🤖 LLaDA Chatbot
            
            Chat with LLaDA (Large Language Diffusion Models) - a diffusion-based language model that rivals LLaMA3 8B in performance.
            
            **Model:** LLaDA-8B-Instruct  
            **Paper:** [Large Language Diffusion Models](https://arxiv.org/abs/2502.09992)  
            **Repository:** [ML-GSAI/LLaDA](https://github.com/ML-GSAI/LLaDA)
            
            ---
            """
        )
        
        # Status indicator
        status = gr.Markdown(
            f"**Status:** {'✅ Model loaded successfully!' if model_loaded else '❌ Model loading failed. Please check the console for errors.'}"
        )
        
        # Chat interface
        chatbot_interface = gr.Chatbot(
            label="Chat with LLaDA",
            height=500,
            show_label=True,
            container=True,
            bubble_full_width=False
        )
        
        # Input components
        with gr.Row():
            msg_input = gr.Textbox(
                placeholder="Type your message here...",
                label="Your Message",
                lines=2,
                scale=4
            )
            send_btn = gr.Button("Send", variant="primary", scale=1)
        
        # Advanced settings
        with gr.Accordion("Advanced Settings", open=False):
            with gr.Row():
                max_length = gr.Slider(
                    minimum=50,
                    maximum=1024,
                    value=512,
                    step=50,
                    label="Max Response Length"
                )
                temperature = gr.Slider(
                    minimum=0.1,
                    maximum=2.0,
                    value=0.7,
                    step=0.1,
                    label="Temperature"
                )
                top_p = gr.Slider(
                    minimum=0.1,
                    maximum=1.0,
                    value=0.9,
                    step=0.05,
                    label="Top-p"
                )
        
        # Clear button
        clear_btn = gr.Button("Clear Chat", variant="secondary")
        
        # Event handlers
        def respond(message, history, max_len, temp, top_p_val):
            if not message.strip():
                return history, ""
            
            # Add user message to history
            history.append([message, None])
            
            # Generate response
            response = chatbot.generate_response(
                message, 
                history[:-1],  # Exclude the current message
                max_length=max_len,
                temperature=temp,
                top_p=top_p_val
            )
            
            # Update history with response
            history[-1][1] = response
            
            return history, ""
        
        def clear_chat():
            return [], ""
        
        # Connect events
        send_btn.click(
            respond,
            inputs=[msg_input, chatbot_interface, max_length, temperature, top_p],
            outputs=[chatbot_interface, msg_input]
        )
        
        msg_input.submit(
            respond,
            inputs=[msg_input, chatbot_interface, max_length, temperature, top_p],
            outputs=[chatbot_interface, msg_input]
        )
        
        clear_btn.click(
            clear_chat,
            outputs=[chatbot_interface, msg_input]
        )
        
        # Example prompts
        gr.Markdown(
            """
            ### 💡 Try these example prompts:
            - "Explain quantum computing in simple terms"
            - "Write a short story about a robot learning to paint"
            - "What are the benefits of renewable energy?"
            - "Help me plan a healthy meal for dinner"
            """
        )
    
    return interface

if __name__ == "__main__":
    # Create and launch the interface
    interface = create_chatbot_interface()
    interface.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=False,
        show_error=True,
        quiet=False
    )
