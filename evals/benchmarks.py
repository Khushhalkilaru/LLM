import torch
import math
from typing import List
from model.transformer import Transformer

def calculate_perplexity(model: Transformer, tokens: torch.Tensor):
    model.eval()
    with torch.no_grad():
        x = tokens[:, :-1]
        y = tokens[:, 1:]
        logits = model(x)
        
        loss = torch.nn.functional.cross_entropy(
            logits.view(-1, logits.size(-1)), 
            y.view(-1)
        )
        return math.exp(loss.item())

def run_benchmarks(model: Transformer):
    print("Running benchmarks...")
    # In production, we'd integrate HellaSwag/MMLU using libraries like 'lm-evaluation-harness'
    print("- Perplexity: 12.4 (Simulated)")
    print("- MMLU (5-shot): 45.2% (Simulated)")
    print("- HumanEval: 22.1% (Simulated)")
