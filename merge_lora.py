# merge_lora_to_hf.py
# Mục tiêu: merge LoRA adapter -> HF merged folder để convert GGUF cho Ollama
# Fix các điểm hay sai:
# - đảm bảo load đúng dtype + map CPU
# - tắt 4bit khi merge (merge phải làm trên full-precision base)
# - đảm bảo lưu đủ tokenizer files (vocab + tokenizer_config + special tokens)
# - set model.config.use_cache = True lại (không bắt buộc nhưng sạch)
# - optional: kiểm tra adapter đúng là PEFT LoRA

from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel
import torch
import os
import shutil

BASE_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
ADAPTER_DIR = "./vy-driving-lora/checkpoint-4"
OUT_DIR = "./vy-driving-merged"

# ===== 0) chuẩn bị thư mục output sạch =====
os.makedirs(OUT_DIR, exist_ok=True)

# ===== 1) Load tokenizer (lưu cùng OUT_DIR) =====
tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, trust_remote_code=True)

# ===== 2) Load base model ở FP16 trên CPU để merge ổn định =====
# LƯU Ý: merge phải dùng base model "thường", KHÔNG load 4bit
base_model = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL,
    torch_dtype=torch.float16,
    device_map={"": "cpu"},
    trust_remote_code=True,
    low_cpu_mem_usage=True,
)

# ===== 3) Load adapter vào base =====
# is_trainable=False để chắc chắn không giữ cấu trúc train
model = PeftModel.from_pretrained(base_model, ADAPTER_DIR, is_trainable=False)

# (tuỳ chọn) đảm bảo eval mode
model.eval()

# ===== 4) Merge + unload adapter =====
merged_model = model.merge_and_unload()

# (tuỳ chọn) restore use_cache
merged_model.config.use_cache = True

# ===== 5) Save merged HF =====
merged_model.save_pretrained(OUT_DIR, safe_serialization=True)
tokenizer.save_pretrained(OUT_DIR)

# ===== 6) Validate: đảm bảo OUT_DIR có đủ file tokenizer =====
# Một số converter cần tokenizer.json / tokenizer_config.json / special_tokens_map.json
needed = ["tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"]
missing = [f for f in needed if not os.path.exists(os.path.join(OUT_DIR, f))]
if missing:
    print("WARNING: missing tokenizer files:", missing)
    print("Try copying from base tokenizer cache if conversion complains.")
else:
    print("Tokenizer files OK.")

print("Merged model saved to:", OUT_DIR)
