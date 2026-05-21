import os
import time
import yaml
import torch
from torch.utils.data import DataLoader
from datasets import load_dataset
from transformers import get_cosine_schedule_with_warmup
from model.transformer import Transformer, ModelArgs
from tokenizer.tokenizer import BPETokenizer

class Pretrainer:
    def __init__(self, config_path):
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Using device: {self.device}")

        # Initialize model
        model_args = ModelArgs(**self.config['model'])
        self.model = Transformer(model_args).to(self.device)
        
        # Tokenizer
        self.tokenizer = BPETokenizer()
        
        # Optimizer
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=float(self.config['training']['learning_rate']),
            weight_decay=float(self.config['training']['weight_decay']),
            betas=(self.config['training']['adam_beta1'], self.config['training']['adam_beta2'])
        )
        
        # Dataset (using a small sample of wikitext for demo/prototype)
        self.dataset = load_dataset("wikitext", "wikitext-2-raw-v1", split="train", streaming=False)
        
    def data_generator(self):
        # Simple data loader logic for prototype
        # In production, we'd use a more sophisticated streaming loader
        for item in self.dataset:
            text = item['text']
            if len(text) < 10: continue
            tokens = self.tokenizer.encode(text, bos=True, eos=True)
            if len(tokens) > self.config['model']['max_seq_len']:
                tokens = tokens[:self.config['model']['max_seq_len']]
            
            x = torch.tensor(tokens[:-1]).unsqueeze(0)
            y = torch.tensor(tokens[1:]).unsqueeze(0)
            yield x, y

    def train(self):
        self.model.train()
        start_time = time.time()
        
        # For prototype, just run a few steps
        max_steps = 10
        print(f"Starting training for {max_steps} steps...")
        
        gen = self.data_generator()
        for step in range(max_steps):
            try:
                x, y = next(gen)
            except StopIteration:
                break
                
            x, y = x.to(self.device), y.to(self.device)
            
            self.optimizer.zero_grad()
            logits = self.model(x)
            
            loss = torch.nn.functional.cross_entropy(
                logits.view(-1, logits.size(-1)), 
                y.view(-1)
            )
            
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config['training']['grad_clip'])
            self.optimizer.step()
            
            if step % 1 == 0:
                print(f"Step {step} | Loss: {loss.item():.4f}")
        
        print(f"Training completed in {time.time() - start_time:.2f} seconds")

if __name__ == "__main__":
    # Use a tiny config for testing
    os.makedirs("config", exist_ok=True)
    with open("config/tiny.yaml", "w") as f:
        f.write("""
model:
  dim: 128
  n_layers: 2
  n_heads: 4
  n_kv_heads: 2
  vocab_size: 100284
  hidden_dim: 256
  multiple_of: 32
  norm_eps: 1e-5
  max_seq_len: 128
training:
  learning_rate: 1e-4
  weight_decay: 0.1
  adam_beta1: 0.9
  adam_beta2: 0.95
  grad_clip: 1.0
""")
    
    pretrainer = Pretrainer("config/tiny.yaml")
    pretrainer.train()
