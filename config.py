from dataclasses import dataclass, field
from typing import List


@dataclass
class SpecialTokens:
    pad_token: str = "<|pad|>"          # id: 0
    eos_token: str = "<|endoftext|>"    # id: 1
    im_start_token: str = "<|im_start|>"  # id: 2
    im_end_token: str = "<|im_end|>"    # id: 3
    unk_token: str = "<|unk|>"          # id: 4

    def to_list(self) -> List[str]:
        return [
            self.pad_token,
            self.eos_token,
            self.im_start_token,
            self.im_end_token,
            self.unk_token,
        ]


@dataclass
class ModelConfig:
    """
    Kiến trúc hiện đại (Llama-3 / Qwen style) ~70.80M tham số:
    - RMSNorm + RoPE + SwiGLU + GQA (9 Q heads, 3 KV heads) + Weight Tying
    - Exact params: 70,797,888
    """
    vocab_size: int = 24576
    d_model: int = 576
    n_layers: int = 16
    n_heads: int = 9          # head_dim = 64
    n_kv_heads: int = 3       # GQA 3:1
    d_ff: int = 1536          # 8/3 * d_model cho SwiGLU
    max_seq_len: int = 512
    rope_theta: float = 10000.0
    rms_norm_eps: float = 1e-6
    dropout: float = 0.0
    tie_word_embeddings: bool = True

    pad_token_id: int = 0
    eos_token_id: int = 1
    im_start_token_id: int = 2
    im_end_token_id: int = 3


@dataclass
class DataConfig:
    tokenizer_path: str = "artifacts/tokenizer/tokenizer.json"
    pretrain_train_bin: str = "data/pretrain_train.bin"
    pretrain_val_bin: str = "data/pretrain_val.bin"
    sft_train_ids_bin: str = "data/sft_train_ids.bin"
    sft_train_labels_bin: str = "data/sft_train_labels.bin"
    sft_val_ids_bin: str = "data/sft_val_ids.bin"
    sft_val_labels_bin: str = "data/sft_val_labels.bin"

    # Tổng token pretrain mục tiêu: 2 tỷ token (1.98B train + 20M val)
    target_pretrain_tokens: int = 2_000_000_000
    val_pretrain_tokens: int = 20_000_000
    tokenizer_train_docs: int = 250_000

    # Số mẫu hội thoại tổng hợp tạo bằng Python rule/template
    synthetic_pretrain_docs: int = 40_000
    synthetic_sft_samples: int = 35_000


@dataclass
class PretrainTrainConfig:
    """
    Tối ưu cho 2x Tesla T4 (16GB VRAM/GPU) trên Kaggle:
    - micro_batch_size=16 * seq_len=512 * 2 GPUs * grad_accum=8 = 131,072 tokens/step
    - 2B tokens / 131,072 ≈ 15,259 steps
    """
    out_dir: str = "checkpoints/pretrain"
    micro_batch_size: int = 16
    grad_accum_steps: int = 8
    max_steps: int = 15260
    max_lr: float = 6e-4
    min_lr: float = 6e-5
    warmup_steps: int = 500
    weight_decay: float = 0.1
    grad_clip: float = 1.0
    eval_interval: int = 500
    eval_batches: int = 40
    save_interval: int = 500
    log_interval: int = 20
    seed: int = 42


@dataclass
class SFTTrainConfig:
    """
    Fine-tune trò chuyện (chỉ tính loss trên phần trả lời của assistant)
    """
    out_dir: str = "checkpoints/sft"
    micro_batch_size: int = 16
    grad_accum_steps: int = 4
    epochs: int = 3
    max_lr: float = 5e-5
    min_lr: float = 5e-6
    warmup_ratio: float = 0.05
    weight_decay: float = 0.05
    grad_clip: float = 1.0
    dropout: float = 0.05
    eval_interval: int = 200
    eval_batches: int = 30
    save_interval: int = 300
    log_interval: int = 10
    seed: int = 42


SYSTEM_PROMPT: str = (
    "Bạn là VietMini, một trợ lý AI tiếng Việt thân thiện, trung thực, "
    "trả lời ngắn gọn, rõ ràng và không bịa đặt thông tin."
)
