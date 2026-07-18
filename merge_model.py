import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
import argparse
import os

def merge_and_export(base_model_id, adapter_path, output_dir):
    print(f"Loading base model: {base_model_id}")
    # Load base model on CPU to avoid OOM issues during merging
    base_model = AutoModelForCausalLM.from_pretrained(
        base_model_id,
        torch_dtype=torch.bfloat16,
        device_map="cpu"
    )
    
    tokenizer = AutoTokenizer.from_pretrained(base_model_id)
    
    print(f"Loading LoRA adapter from {adapter_path}...")
    model = PeftModel.from_pretrained(base_model, adapter_path)
    
    print("Merging weights (this may take a moment)...")
    merged_model = model.merge_and_unload()
    
    print(f"Saving merged model to {output_dir}...")
    os.makedirs(output_dir, exist_ok=True)
    merged_model.save_pretrained(output_dir, safe_serialization=True)
    tokenizer.save_pretrained(output_dir)
    print("Successfully merged and saved model!")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Merge LoRA adapters into base model.")
    parser.add_argument("--base_model", type=str, default="Qwen/Qwen3.5-4B", help="Hugging Face model ID")
    parser.add_argument("--adapter_path", type=str, default="models/qwen3.5-4b-mtg-lora", help="Path to LoRA weights")
    parser.add_argument("--output_dir", type=str, default="models/qwen3.5-4b-mtg-merged", help="Output directory")
    
    args = parser.parse_args()
    merge_and_export(args.base_model, args.adapter_path, args.output_dir)
