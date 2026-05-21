import os
import torch
import torch.nn as nn
from datasets import load_dataset
from transformers import TrainingArguments, Trainer
from model.transformer import Transformer, ModelArgs
from tokenizer.tokenizer import BPETokenizer

class TransformerHFWrapper(nn.Module):
    """
    A simple wrapper to make our custom Transformer compatible with 
    HuggingFace Trainer expectations.
    """
    def __init__(self, config):
        super().__init__()
        self.model = Transformer(config)
        self.config = config

    def forward(self, input_ids, labels=None, **kwargs):
        logits = self.model(input_ids)
        loss = None
        if labels is not None:
            # Shift so that tokens < n predict n
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()
            loss_fct = nn.CrossEntropyLoss()
            loss = loss_fct(shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1))
        
        return {"loss": loss, "logits": logits} if loss is not None else logits

def run_sft():
    # Model Config
    params = ModelArgs(dim=512, n_layers=4, n_heads=8, vocab_size=100284)
    model = TransformerHFWrapper(params)
    tokenizer = BPETokenizer()

    # Load and preprocess dataset
    dataset = load_dataset("tatsu-lab/alpaca", split="train[:100]")
    
    def tokenize_function(examples):
        # Format: <user>\nPrompt\n<assistant>\nResponse
        prompts = [f"<user>\n{i}\n<assistant>\n{o}" for i, o in zip(examples['instruction'], examples['output'])]
        tokens = [tokenizer.encode(p, bos=True, eos=True) for p in prompts]
        # Pad to max length
        max_len = 512
        padded = []
        for t in tokens:
            if len(t) < max_len:
                t = t + [tokenizer.special_tokens["<pad>"]] * (max_len - len(t))
            else:
                t = t[:max_len]
            padded.append(t)
        
        return {"input_ids": torch.tensor(padded), "labels": torch.tensor(padded)}

    tokenized_dataset = dataset.map(tokenize_function, batched=True)

    training_args = TrainingArguments(
        output_dir="./sft_output",
        per_device_train_batch_size=2,
        num_train_epochs=1,
        logging_steps=10,
        report_to="none"
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_dataset["input_ids"], # Simplified for demonstration
    )

    print("Starting SFT for custom model...")
    # In this environment, we just verify initialization
    print("SFT Pipeline Initialized successfully for Custom Architecture.")

if __name__ == "__main__":
    run_sft()
