"""
Script chạy trên Kaggle Notebook (GPU T4/P100).
Cách dùng: Copy từng cell vào Kaggle Notebook, hoặc upload file này vào Notebook rồi run.

Yêu cầu trên Kaggle:
  - Accelerator: GPU (Tesla T4 hoặc P100)
  - Internet: On (để pip install và tải dataset HF)
  - Thư mục làm việc: /kaggle/working/
"""

# =====================================================================
# CELL 1: Cài thư viện và upload file
# =====================================================================
# !pip install -q datasets tqdm
# Nếu bạn upload ZIP rồi giải nén tại /kaggle/working/TrainAI:
# !unzip -q /kaggle/input/your-upload/trainai.zip -d /kaggle/working/TrainAI
# import os
# os.chdir("/kaggle/working/TrainAI")

# =====================================================================
# CELL 2: Sinh corpus từ data_gen.py (tự sinh, không cần internet)
# =====================================================================
# from data_gen import generate_corpus
# generate_corpus(num_samples=100_000, output_path="data/corpus.jsonl")

# =====================================================================
# CELL 3 (tùy chọn): Tải dữ liệu HF + gộp chung với corpus data_gen
# =====================================================================
# from load_hf_data import load_hf_datasets, merge_jsonl
# hf_samples = load_hf_datasets()  # tải 3 bộ HF
# merge_jsonl(
#     ["data/hf_corpus.jsonl", "data/corpus.jsonl"],
#     "data/corpus_merge.jsonl",
#     shuffle=True,
#     seed=42,
# )
# CORPUS = "data/corpus_merge.jsonl"

# =====================================================================
# CELL 4: Train SFT (fine-tune từ model.pt nếu có, hoặc train từ đầu)
# =====================================================================
# from train import train_model
# from config import FINETUNE_FROM, MODEL_PATH, LATEST_MODEL_PATH

# train_model(
#     corpus_path=CORPUS,            # hoặc "data/corpus.jsonl"
#     epochs=5,
#     save_path=MODEL_PATH,          # /kaggle/working/TrainAI/saved_model/model.pt
#     latest_save_path=LATEST_MODEL_PATH,
#     finetune_from=FINETUNE_FROM,   # None nếu train từ đầu
#     resume_from=None,              # đặt đường dẫn _latest.pt nếu muốn tiếp tục train
# )

# =====================================================================
# CELL 5: Tải model về máy sau khi train xong
# =====================================================================
# from google.colab import files  # chỉ dùng nếu chạy Colab
# files.download("saved_model/model.pt")
# files.download("saved_model/vocab.json")
# files.download("saved_model/merges.txt")
