# VietMini-70M (Train từ đầu trên 2x GPU T4 Kaggle)

Mô hình ngôn ngữ trò chuyện tiếng Việt **70.80M tham số** tự huấn luyện từ đầu với kiến trúc hiện đại (**RMSNorm, RoPE, SwiGLU, GQA, Weight Tying**), `max_seq_len=512`, dữ liệu **2 tỷ token** và quy trình **Pretrain -> SFT ChatML**.

## Quy trình chạy trên Kaggle (Chọn Accelerator: GPU T4 x2)

### Bước 1: Cài thư viện
pip install -r requirements.txt
Bước 2: Train Tokenizer tiếng Việt (~24.5k vocab)

python tokenizer.py --train
Bước 3: Chuẩn bị dữ liệu 2 tỷ token Pretrain + dữ liệu Chat SFT
(File pretrain_train.bin sẽ nặng ~4 GB; bạn có thể kiểm tra dung lượng đĩa Kaggle còn trống ~19 GB trước khi chạy)

python data_gen.py --mode all
Bước 4: Pretrain trên 2x GPU T4 (~10-12 tiếng cho 2B tokens)

torchrun --nproc_per_node=2 train.py --stage pretrain
Nếu hết phiên 12 tiếng của Kaggle, lưu lại thư mục checkpoints/pretrain/ và data/, sau đó ở phiên mới chạy lại với cờ --resume:

torchrun --nproc_per_node=2 train.py --stage pretrain --resume
Bước 5: SFT để biến model thành Chatbot (không nối tiếp câu)

torchrun --nproc_per_node=2 train.py --stage sft --init_from checkpoints/pretrain/best.pt
Bước 6: Trò chuyện với Bot

python infer.py --ckpt checkpoints/sft/best.pt
