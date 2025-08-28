# QLoRA fine-tune script for Microsoft Phi-1.5 (~1.3B)
# This script is written as a runnable Jupyter / Colab style Python file.
# It loads microsoft/phi-1_5, applies 4-bit quantization via bitsandbytes,
# sets up LoRA adapters (PEFT), tokenizes a small dataset, and runs a quick
# training loop using Hugging Face Trainer.

# -----------------------------
# Cell 1: Install dependencies
# -----------------------------
# Run this cell in Colab / Notebook once before executing the rest.
# If you already installed these packages, you can skip this step.
# Note: restart the runtime after installing new packages (Colab).

# !pip install -q transformers==4.40.0 accelerate datasets bitsandbytes peft safetensors
# !pip install -q 'huggingface-hub>=0.16.0'  # optional

# -----------------------------
# Cell 2: Imports & config
# -----------------------------
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from datasets import load_dataset
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import TrainingArguments, Trainer, DataCollatorForLanguageModeling
import torch
import math
import os

# -----------------------------
# Cell 3: Model & Tokenizer
# -----------------------------
# Model: microsoft/phi-1_5 (~1.3B)
model_name = "microsoft/phi-1_5"

# Optional: if you hit HF gating or want to use a token, login first:
# from huggingface_hub import login
# login()  # will prompt for token

print("Loading tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)

# Ensure pad token exists for batching/padding
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

# Bits & Bytes quantization config for 4-bit QLoRA-style loading
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_use_double_quant=True,
    bnb_4bit_compute_dtype=torch.float16
)

print("Loading model with 4-bit quantization (this will download weights and may take a while)...")
model = AutoModelForCausalLM.from_pretrained(
    model_name,
    quantization_config=bnb_config,
    device_map="auto",
    trust_remote_code=False
)

# Prepare the k-bit model for PEFT/QLoRA (this inserts necessary wrappers)
model = prepare_model_for_kbit_training(model)
print("Model loaded and prepared for k-bit training.")

# -----------------------------
# Cell 4: Dataset (tiny demo) -- replace with your data
# -----------------------------
# For quick experiments we use a small subset of WikiText-2. Replace with your dataset for real training.
dataset = load_dataset("wikitext", "wikitext-2-raw-v1")
# Select a small subset for demo - increase for real runs
train_dataset = dataset["train"].select(range(2000))
val_dataset = dataset["validation"].select(range(500))

# Tokenization
max_length = 512

def tokenize_fn(batch):
    return tokenizer(batch["text"], truncation=True, padding="max_length", max_length=max_length)

# Ensure pad token is set (again, safe)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

print("Tokenizing datasets (this may take a while)...")
train_tok = train_dataset.map(tokenize_fn, batched=True, remove_columns=["text"]) 
val_tok = val_dataset.map(tokenize_fn, batched=True, remove_columns=["text"]) 

# Convert to format expected by Trainer (input_ids + attention_mask)
train_tok.set_format(type="torch", columns=["input_ids", "attention_mask"]) 
val_tok.set_format(type="torch", columns=["input_ids", "attention_mask"]) 

# -----------------------------
# Cell 5: Apply LoRA (PEFT)
# -----------------------------
peft_config = LoraConfig(
    r=8,
    lora_alpha=32,
    target_modules=["q_proj", "v_proj"],  # typical for transformer attention; adjust if different
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM"
)

model = get_peft_model(model, peft_config)
print("LoRA adapters applied. Trainable params:")

# Print trainable parameters summary
trainable_params = 0
all_param = 0
for _, param in model.named_parameters():
    num = param.numel()
    all_param += num
    if param.requires_grad:
        trainable_params += num

print(f"All params: {all_param:,}")
print(f"Trainable params (LoRA): {trainable_params:,} ({100*trainable_params/all_param:.4f}%)")

# -----------------------------
# Cell 6: Data collator and training args
# -----------------------------
data_collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)

training_args = TrainingArguments(
    output_dir="./qlora_phi1_5_out",
    per_device_train_batch_size=2,
    per_device_eval_batch_size=2,
    gradient_accumulation_steps=8,  # effective batch size = 2 * 8 = 16
    num_train_epochs=3,
    learning_rate=2e-4,
    logging_steps=50,
    evaluation_strategy="epoch",
    save_strategy="epoch",
    fp16=True,
    optim="adamw_torch",
    remove_unused_columns=False
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_tok,
    eval_dataset=val_tok,
    data_collator=data_collator,
    tokenizer=tokenizer
)

# -----------------------------
# Cell 7: Train
# -----------------------------
# trainer.train()  # uncomment to start training

# -----------------------------
# Cell 8: Save only LoRA adapters (small) and tokenizer
# -----------------------------
# After training, save the adapters and tokenizer
# model.save_pretrained("./qlora_phi1_5_adapters")
# tokenizer.save_pretrained("./qlora_phi1_5_adapters")

# To load later:
# from peft import PeftModel
# base = AutoModelForCausalLM.from_pretrained(model_name, quantization_config=bnb_config, device_map="auto")
# model = PeftModel.from_pretrained(base, "./qlora_phi1_5_adapters")

# -----------------------------
# Cell 9: Quick evaluation example
# -----------------------------
# prompt = "Write a short explanation of Newton's first law:"
# inputs = tokenizer(prompt, return_tensors="pt").to("cuda")
# outputs = model.generate(**inputs, max_new_tokens=128, do_sample=True, temperature=0.8, top_p=0.95)
# print(tokenizer.decode(outputs[0], skip_special_tokens=True))

# -----------------------------
# Notes & tips
# -----------------------------
# - Increase train dataset size and lower learning rate for better generalization.
# - For production/large-scale runs, use SageMaker / multi-GPU with accelerate.
# - If you face memory issues, increase gradient_accumulation_steps or reduce per_device_train_batch_size.
# - If `microsoft/phi-1_5` is gated in the future, authenticate with huggingface_hub.login(token).
