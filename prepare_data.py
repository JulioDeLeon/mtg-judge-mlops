import os
from datasets import load_dataset
import pandas as pd

def inspect_and_prepare():
    print("Loading nelsntk/mtg-data dataset...")
    try:
        # Load dataset from Hugging Face
        dataset = load_dataset("nelsntk/mtg-data")
        print("Dataset loaded successfully!")
        print("Splits available:", list(dataset.keys()))
        
        # Display the first few examples to inspect keys
        sample_split = list(dataset.keys())[0]
        sample_df = pd.DataFrame(dataset[sample_split].select(range(5)))
        print("\nFirst few rows of the dataset:")
        print(sample_df.head(2))
        print("\nColumns:", sample_df.columns)
        
        # Format dataset to ChatML / conversational format for Qwen
        def format_to_conversational(example):
            system_prompt = "You are a helpful and precise Magic: The Gathering rules expert. Answer questions accurately based on official MTG Comprehensive Rules and card rulings."
            
            # Check fields in nelsntk/mtg-data. Usually it has 'prompt' and 'response', or 'question' and 'answer'.
            user_content = example.get("prompt", example.get("question", example.get("instruction", "")))
            assistant_content = example.get("response", example.get("answer", example.get("output", "")))
            
            return {
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_content},
                    {"role": "assistant", "content": assistant_content}
                ]
            }
        
        print("\nFormatting dataset...")
        formatted_dataset = dataset.map(format_to_conversational)
        
        # Merge all splits into a single Dataset
        from datasets import concatenate_datasets
        all_splits = [formatted_dataset[split] for split in formatted_dataset.keys()]
        merged_dataset = concatenate_datasets(all_splits)
        
        # Keep ONLY the messages column to avoid TRL column collision
        merged_dataset = merged_dataset.select_columns(["messages"])
        
        # Inject custom augmented dataset if it exists
        custom_data_path = "data/custom_rules_dataset.jsonl"
        if os.path.exists(custom_data_path):
            print(f"Injecting custom augmented dataset from {custom_data_path}...")
            from datasets import load_dataset as hf_load
            custom_dataset = hf_load("json", data_files=custom_data_path, split="train")
            merged_dataset = concatenate_datasets([merged_dataset, custom_dataset])
            print(f"Successfully merged custom data. Total examples: {len(merged_dataset)}")
        
        # Shuffle and split into train and test (validation)
        shuffled_dataset = merged_dataset.shuffle(seed=42)
        split_dataset = shuffled_dataset.train_test_split(test_size=0.05, seed=42)
        
        # Save a sample to inspect
        print("Sample formatted message:")
        print(split_dataset["train"][0]["messages"])
        
        # Save formatted dataset locally
        os.makedirs("data", exist_ok=True)
        split_dataset.save_to_disk("data/mtg_chat_dataset")
        print("\nDataset successfully prepared with train/test splits and saved to data/mtg_chat_dataset!")
        
    except Exception as e:
        print(f"Error preparing dataset: {e}")

if __name__ == "__main__":
    inspect_and_prepare()
