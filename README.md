# LLaDA Chatbot

A Gradio-based chatbot using LLaDA (Large Language Diffusion Models) - a diffusion-based language model that rivals LLaMA3 8B in performance.

## About LLaDA

LLaDA (**L**arge **La**nguage **D**iffusion with m**A**sking) is a diffusion model with an unprecedented 8B scale, trained entirely from scratch. It employs a masking ratio that varies randomly between 0 and 1, making it a generative model that can perform in-context learning and instruction-following.

- **Paper:** [Large Language Diffusion Models](https://arxiv.org/abs/2502.09992)
- **Repository:** [ML-GSAI/LLaDA](https://github.com/ML-GSAI/LLaDA)
- **Model:** LLaDA-8B-Instruct

## Features

- 🤖 Interactive chat interface using Gradio
- 🎛️ Adjustable generation parameters (temperature, top-p, max length)
- 💬 Chat history management
- 🎨 Clean, modern UI design
- ⚡ Optimized for both CPU and GPU inference

## Setup

### Prerequisites

- Python 3.11
- Conda environment manager
- CUDA-compatible GPU (recommended for better performance)

### Installation

1. **Create and activate the conda environment:**
   ```bash
   conda create -n ladda2 python=3.11 -y
   conda activate ladda2
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Run the chatbot:**
   ```bash
   python run_chatbot.py
   ```

   Or directly:
   ```bash
   python llada_chatbot.py
   ```

## Usage

1. **Start the chatbot** using one of the commands above
2. **Open your browser** and navigate to `http://localhost:7860`
3. **Start chatting** with LLaDA by typing your message in the input box
4. **Adjust settings** using the Advanced Settings panel if needed

### Example Prompts

- "Explain quantum computing in simple terms"
- "Write a short story about a robot learning to paint"
- "What are the benefits of renewable energy?"
- "Help me plan a healthy meal for dinner"

## Configuration

### Advanced Settings

- **Max Response Length:** Control the maximum length of generated responses (50-1024 tokens)
- **Temperature:** Control randomness in generation (0.1-2.0, lower = more focused)
- **Top-p:** Control diversity via nucleus sampling (0.1-1.0, lower = more focused)

### Model Settings

The chatbot uses the `ML-GSAI/LLaDA-8B-Instruct` model by default. You can modify this in the `LLaDAChatbot` class initialization.

## Technical Details

### Model Architecture

LLaDA uses a Transformer architecture similar to GPT, but with a key difference in probabilistic modeling:
- **GPT:** Autoregressive next-token prediction
- **LLaDA:** Diffusion model for probabilistic modeling

### Performance Notes

- **Sampling Speed:** Currently slower than autoregressive models due to fixed context length and lack of KV-Cache optimization
- **Memory Usage:** Requires significant GPU memory for the 8B parameter model
- **Quality:** Achieves optimal performance when sampling steps equal response length

## Troubleshooting

### Common Issues

1. **Model Loading Fails:**
   - Ensure you have sufficient memory (8GB+ RAM recommended)
   - Check internet connection for model download
   - Verify transformers version compatibility

2. **CUDA Out of Memory:**
   - The model will automatically fall back to CPU if GPU memory is insufficient
   - Consider using a smaller model or reducing max_length

3. **Slow Generation:**
   - This is expected behavior for diffusion models
   - Consider reducing max_length for faster responses

### Getting Help

- Check the [LLaDA repository](https://github.com/ML-GSAI/LLaDA) for updates
- Review the [paper](https://arxiv.org/abs/2502.09992) for technical details
- Open an issue in this repository for chatbot-specific problems

## License

This project is licensed under the MIT License - see the [LLaDA repository](https://github.com/ML-GSAI/LLaDA) for details.

## Citation

If you use this chatbot or the LLaDA model, please cite:

```bibtex
@article{nie2025large,
  title={Large Language Diffusion Models},
  author={Nie, Shen and Zhu, Fengqi and You, Zebin and Zhang, Xiaolu and Ou, Jingyang and Hu, Jun and Zhou, Jun and Lin, Yankai and Wen, Ji-Rong and Li, Chongxuan},
  journal={arXiv preprint arXiv:2502.09992},
  year={2025}
}
```
