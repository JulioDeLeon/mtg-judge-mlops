import argparse
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

def generate_response(model, tokenizer, prompt, max_new_tokens=512):
    messages = [
        {"role": "system", "content": "You are a helpful and precise Magic: The Gathering rules expert. Answer questions accurately based on official MTG Comprehensive Rules and card rulings."},
        {"role": "user", "content": prompt}
    ]
    
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    model_inputs = tokenizer([text], return_tensors="pt").to(model.device)
    
    with torch.no_grad():
        generated_ids = model.generate(
            **model_inputs,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=0.7,
            top_p=0.9
        )
    
    # Strip the input tokens from output
    generated_ids = [
        output_ids[len(input_ids):] for input_ids, output_ids in zip(model_inputs.input_ids, generated_ids)
    ]
    
    response = tokenizer.batch_decode(generated_ids, skip_special_tokens=True)[0]
    return response

def main():
    parser = argparse.ArgumentParser(description="Test MTG Model Inference")
    parser.add_argument("--model_id", type=str, default="Qwen/Qwen3.5-4B", help="Base model ID")
    parser.add_argument("--adapter_path", type=str, default=None, help="Path to LoRA adapter")
    parser.add_argument("--max_new_tokens", type=int, default=1024, help="Maximum number of tokens to generate")
    parser.add_argument("--prompt", type=str, required=True, help="Question/prompt about MTG rules or cards")
    args = parser.parse_args()
    
    print(f"Loading tokenizer for {args.model_id}...")
    tokenizer = AutoTokenizer.from_pretrained(args.model_id, trust_remote_code=True)
    
    print(f"Loading base model {args.model_id}...")
    model = AutoModelForCausalLM.from_pretrained(
        args.model_id,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True
    )
    
    if args.adapter_path:
        print(f"Loading LoRA adapter from {args.adapter_path}...")
        model = PeftModel.from_pretrained(model, args.adapter_path)
    
    print("\n--- Generating Response ---")
    response = generate_response(model, tokenizer, args.prompt, max_new_tokens=args.max_new_tokens)
    print(response)

if __name__ == "__main__":
    # Example usage:
    # python generate.py --prompt "If I cast a spell with cascade and hit a card with adventure, can I cast the adventure side?"
    main()
