# Production-Grade LLM System

A full-stack, decoupled architecture for training and serving Large Language Models.

## 🚀 Quick Start (Zero Budget Deployment)

This system is designed to be trained for free on **Google Colab** and deployed for free on **Hugging Face Spaces** (Backend) and **Vercel** (Frontend).

### 1. Training (Google Colab / Kaggle)
1. Open a new Notebook in Google Colab.
2. Clone this repo: `!git clone <your-repo-url>`
3. Install dependencies: `!pip install -r requirements.txt`
4. Run pre-training: `!make train` or SFT: `!make finetune`
5. Save your model to Hugging Face Hub using the scripts in `pretrain/`.

### 2. Backend Deployment (Hugging Face Spaces)
1. Create a new "Space" on Hugging Face (Docker SDK).
2. Push this repository to the Space.
3. The Space will automatically build the `Dockerfile` and start the FastAPI server.
4. Your API will be available at `https://<your-username>-<space-name>.hf.space`.

### 3. Frontend Deployment (Vercel)
1. Push the `frontend/` folder to a new GitHub repository.
2. Connect the repository to Vercel.
3. Set an environment variable `BACKEND_URL` to your Hugging Face Space URL.
4. Deploy!

---

## 🏗 Architecture Overview

- **`model/`**: Decoder-only transformer with RoPE, GQA, RMSNorm, and SwiGLU. Supports scales from 1B to 13B.
- **`tokenizer/`**: BPE tokenizer using Tiktoken with custom special tokens.
- **`pretrain/`**: Distributed training pipeline with mixed precision and FSDP support.
- **`alignment/`**: SFT and DPO (Direct Preference Optimization) scripts with LoRA/QLoRA.
- **`inference/`**: Optimized inference engine with KV-caching and sampling strategies.
- **`server/`**: FastAPI implementation of OpenAI-compatible chat endpoints.
- **`frontend/`**: Modern React/Next.js chat interface.
- **`safety/`**: Content filtering and injection defense layer.

## 🛠 Commands

| Task | Command |
| --- | --- |
| Test Model | `make test` |
| Pre-train | `make train` |
| Fine-tune | `make finetune` |
| Serve API | `make serve` |
| Run Evals | `make eval` |

## ⚙️ Configuration
Modify `config/1b.yaml` or `config/7b.yaml` to adjust model dimensions, layers, and training hyperparameters.
