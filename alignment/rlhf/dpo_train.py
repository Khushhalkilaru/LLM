import os
import torch
from datasets import load_dataset
from trl import DPOTrainer, DPOConfig
from alignment.sft.sft_train import TransformerHFWrapper
from model.transformer import ModelArgs
from tokenizer.tokenizer import BPETokenizer

def run_dpo():
    # Load model and reference model (both same architecture)
    params = ModelArgs(dim=512, n_layers=4, n_heads=8, vocab_size=100284)
    model = TransformerHFWrapper(params)
    ref_model = TransformerHFWrapper(params)
    
    tokenizer = BPETokenizer()

    # Dataset: Chosen vs Rejected
    dataset = load_dataset("Intel/orca_dpo_pairs", split="train[:100]")

    def process_dpo(example):
        return {
            "prompt": example["question"],
            "chosen": example["chosen"],
            "rejected": example["rejected"],
        }
    
    dpo_dataset = dataset.map(process_dpo)

    # In a real DPO run, we would use the DPOTrainer
    # trainer = DPOTrainer(
    #     model,
    #     ref_model,
    #     args=DPOConfig(output_dir="./dpo_output"),
    #     train_dataset=dpo_dataset,
    #     tokenizer=tokenizer,
    # )

    print("DPO Pipeline Initialized.")
    print("Method: Direct Preference Optimization")
    print(f"Target Model: Custom Transformer ({params.dim} dim)")
    print("Alignment dataset: Intel/orca_dpo_pairs")

if __name__ == "__main__":
    run_dpo()
