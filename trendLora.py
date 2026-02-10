# trendLora.py
# Fix lỗi "does not require grad" + cấu hình QLoRA chạy VRAM 6GB + giảm "ngáo"

from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    TrainingArguments,
    Trainer,
    BitsAndBytesConfig,
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
import torch
from typing import Dict, Any, List

# ====== 0) Cấu hình ======
MODEL_NAME = "Qwen/Qwen2.5-1.5B-Instruct"
DATA_FILE = "driving_school_cdtb_test.jsonl"   # file jsonl format {"messages":[...]}
OUT_DIR = "./vy-driving-lora"
MAX_LEN = 256  # nếu OOM -> 192

# ====== 1) Load dataset ======
dataset_dict = load_dataset("json", data_files=DATA_FILE)
train_ds = dataset_dict["train"]

# ====== 2) Tokenizer ======
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)

# ====== 3) QLoRA 4-bit config ======
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16,
    bnb_4bit_use_double_quant=True,
)

# ====== 4) Load model ======
model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    quantization_config=bnb_config,
    device_map="auto",
    max_memory={0: "5GiB", "cpu": "24GiB"},
    trust_remote_code=True,
)

# Giảm VRAM khi train
model.gradient_checkpointing_enable()
model.config.use_cache = False

# ✅ QUAN TRỌNG: chuẩn bị model cho k-bit training (nếu không -> no grad)
model = prepare_model_for_kbit_training(model)

# ====== 5) Chuẩn hoá input -> tokens (messages) ======
def format_prompt(example: Dict[str, Any]) -> Dict[str, Any]:
    messages: List[Dict[str, str]] = example["messages"]
    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=False
    )
    tokens = tokenizer(text, truncation=True, max_length=MAX_LEN)
    tokens["labels"] = tokens["input_ids"].copy()
    return tokens

train_ds = train_ds.map(format_prompt, remove_columns=train_ds.column_names)

# ====== 6) LoRA config ======
# Nếu q_proj/v_proj không match (hiếm) -> đổi thành ["q_proj","k_proj","v_proj","o_proj"]
lora_config = LoraConfig(
    r=4,
    lora_alpha=8,
    target_modules=["q_proj", "v_proj"],
    lora_dropout=0.10,
    task_type="CAUSAL_LM",
)

model = get_peft_model(model, lora_config)

# ✅ kiểm tra: phải có trainable params > 0
model.print_trainable_parameters()

# ====== 7) Train args ======
args = TrainingArguments(
    output_dir=OUT_DIR,
    per_device_train_batch_size=1,
    gradient_accumulation_steps=8,
    learning_rate=5e-5,
    num_train_epochs=2,
    warmup_ratio=0.10,
    weight_decay=0.01,
    max_grad_norm=1.0,
    logging_steps=10,
    save_strategy="epoch",
    fp16=False,          # nếu CUDA ổn có thể bật True để nhanh hơn
    report_to="none",
)

# ====== 8) Trainer ======
trainer = Trainer(
    model=model,
    args=args,
    train_dataset=train_ds,
)

trainer.train()
