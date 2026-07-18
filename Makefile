# MLOps Pipeline for Local LLM Fine-Tuning and Ollama Deployment

.PHONY: all data train merge gguf ollama clean

# Variables
PYTHON = .venv/bin/python
BASE_MODEL = Qwen/Qwen3.5-4B
LORA_DIR = models/qwen3.5-4b-mtg-lora
MERGED_DIR = models/qwen3.5-4b-mtg-merged
GGUF_FILE = models/qwen3.5-4b-mtg.gguf
OLLAMA_MODEL_NAME = mtg-judge-4b

all: data train merge gguf ollama

# Step 1: Augment Data (Parse custom text files into JSONL)
augment:
	@echo "==> Augmenting Dataset with Custom Rules"
	$(PYTHON) augment_dataset.py

# Step 2: Prepare the final dataset (Merge HF and Custom Data)
data: augment
	@echo "==> Preparing Final Dataset"
	$(PYTHON) prepare_data.py

# Step 2: Fine-tune the model using Hugging Face TRL (Industry Standard)
train: data
	@echo "==> Running Fine-Tuning"
	$(PYTHON) finetune.py

# Step 3: Merge LoRA adapter weights back into the base model
merge:
	@echo "==> Merging LoRA Weights"
	$(PYTHON) merge_model.py --base_model $(BASE_MODEL) --adapter_path $(LORA_DIR) --output_dir $(MERGED_DIR)

# Step 4: Convert to GGUF format using llama.cpp
# Note: We clone llama.cpp into a temporary directory if it doesn't exist
gguf: merge
	@echo "==> Converting Merged Model to GGUF"
	@if [ ! -d "llama.cpp" ]; then \
		git clone https://github.com/ggerganov/llama.cpp.git; \
		uv pip install -r llama.cpp/requirements.txt; \
	fi
	@echo "==> Compiling llama.cpp C++ binaries via CMake..."
	cd llama.cpp && cmake -B build && cmake --build build --config Release -j4 --target llama-quantize
	@echo "==> Converting to base FP16 GGUF..."
	cd llama.cpp && ../.venv/bin/python convert_hf_to_gguf.py ../$(MERGED_DIR) --outfile ../models/qwen3.5-4b-mtg-f16.gguf --outtype f16 --no-mtp
	@echo "==> Applying Q4_K_M quantization using C++ binary..."
	cd llama.cpp && ./build/bin/llama-quantize ../models/qwen3.5-4b-mtg-f16.gguf ../$(GGUF_FILE) q4_k_m
	@echo "==> Cleaning up intermediate FP16 file..."
	rm -f models/qwen3.5-4b-mtg-f16.gguf

# Step 5: Load the GGUF model into Ollama
ollama: gguf Modelfile
	@echo "==> Creating Ollama Model"
	ollama create $(OLLAMA_MODEL_NAME) -f Modelfile
	@echo "==> Pipeline complete! Run your model with: ollama run $(OLLAMA_MODEL_NAME)"

# Clean up build artifacts
clean:
	rm -rf $(MERGED_DIR)
	rm -f $(GGUF_FILE)
