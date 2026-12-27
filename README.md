# VietMath-70M (Mô hình Giải Toán Tiếng Việt Train Từ Đầu)

Mô hình **69.62M tham số** chuyên giải toán tiếng Việt từng bước (`Lời giải:` -> `Đáp số:`), huấn luyện trên **500M token Pretrain + SFT CoT**, tối ưu cho **2x GPU T4 Kaggle**.

## Chạy chuẩn từng ô trên Kaggle (Accelerator: GPU T4 x2)


# Ô 1: Clone repo, vào đúng thư mục & cài thư viện
!git clone https://github.com/trranvankhoi/TrainAI.git
%cd /kaggle/working/TrainAI
!pip install -q -r requirements.txt

# (Khuyên dùng) Gắn HF_TOKEN để tải nhanh 500M token không bị giới hạn băng thông
import os
os.environ["HF_TOKEN"] = "hf_token_cua_ban"

# Ô 2: Train Tokenizer tách từng chữ số 0-9 (16,384 vocab)
!python3 tokenizer.py --train

# Ô 3: Tạo 500M token Pretrain + SFT giải toán + tập chấm điểm math_eval.jsonl
!python3 data_gen.py --mode all

# Ô 4: Pretrain 500M token trên 2x GPU T4 (~2.5 - 3 tiếng)
!torchrun --nproc_per_node=2 train.py --stage pretrain

# Ô 5: SFT giải toán từng bước (~35 phút)
!torchrun --nproc_per_node=2 train.py --stage sft --init_from checkpoints/pretrain/best.pt

# Ô 6: Chấm điểm tự động (%)
!python3 infer.py --eval

# Ô 7: Giải thử một bài toán ngay trên cell Kaggle
!python3 infer.py --question "Vừa gà vừa chó có 36 con và 100 chân. Hỏi có bao nhiêu con chó?"
