"""
Cấu hình dự án AI nói chuyện tiếng Việt (từ đầu, ~70M tham số, SFT)
Chế độ A: Fine-tune từ model.pt cũ, KHÔNG thay đổi vocab_size / SPECIAL_TOKENS / kiến trúc model.py.
"""

import os
import torch

# ==================== PATH ====================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
MODEL_DIR = os.path.join(BASE_DIR, "saved_model")
CORPUS_PATH = os.path.join(DATA_DIR, "corpus.jsonl")   # dữ liệu hội thoại JSONL
VOCAB_PATH = os.path.join(MODEL_DIR, "vocab.json")
MERGES_PATH = os.path.join(MODEL_DIR, "merges.txt")
MODEL_PATH = os.path.join(MODEL_DIR, "model.pt")       # checkpoint tốt nhất (best loss)
LATEST_MODEL_PATH = os.path.join(MODEL_DIR, "model_latest.pt")  # checkpoint định kỳ (không ghi đè model.pt)

os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)

# ==================== MODEL (~70M params) — KHÔNG THAY ĐỔI KIẾN TRÚC ====================
VOCAB_SIZE = 15000
EMBED_DIM = 768
NUM_LAYERS = 8
NUM_HEADS = 12
FF_DIM = 3072
MAX_LEN = 512
DROPOUT = 0.1

# ==================== TRAINING (SFT) ====================
BATCH_SIZE = 8
LEARNING_RATE = 1e-4          # SFT dùng learning rate nhỏ hơn pre-train
SFT_LR = 1e-4
WARMUP_STEPS = 100
EPOCHS = 5
GRADIENT_ACCUMULATION_STEPS = 4
SAVE_EVERY = 1000
LOG_EVERY = 100
FINETUNE_FROM = MODEL_PATH    # Đường dẫn model.pt cũ để khởi tạo trọng số (None nếu train từ đầu)

# ==================== TOKENIZER ====================
MIN_FREQ = 2
# Giữ nguyên SPECIAL_TOKENS hiện có (không thêm <user>/<assistant> theo Chế độ A)
SPECIAL_TOKENS = ["<pad>", "<unk>", "<bos>", "<eos>", "<mask>"]

# ==================== CHAT FORMAT (text delimiter) ====================
USER_TOKEN = "NguoiDung:"
ASSISTANT_TOKEN = "TroLy:"
EOS_TOKEN = "<eos>"

# ==================== DEVICE & MULTI-GPU ====================
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
NUM_GPUS = torch.cuda.device_count() if torch.cuda.is_available() else 0
print(f"Phát hiện {NUM_GPUS} GPU. Sử dụng thiết bị: {DEVICE}")
