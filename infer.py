"""
Chương trình chat tương tác với mô hình SFT tiếng Việt (từ đầu).

Tính năng:
- Đọc cấu hình từ checkpoint / config.py, tải an toàn (weights_only=False).
- Hỗ trợ lịch sử hội thoại multi-turn (cắt bớt lượt cũ nếu vượt quá MAX_LEN).
- Lệnh 'clear' xóa sạch lịch sử.
- Khi sinh:
  + Bọc lịch sử + câu mới theo Chat Template, kết thúc bằng phần mở đầu của Trợ lý.
  + Chỉ decode phần token mới sinh.
  + Dừng ngay khi gặp <eos> hoặc chuỗi bắt đầu lượt người dùng tiếp theo (NguoiDung:).
  + Hỗ trợ Top-p (nucleus sampling), Repetition Penalty, temperature (mặc định 0.55),
    top_k (mặc định 40) để câu trả lời mạch lạc, không lặp từ.
"""

import os
import torch
from typing import List, Dict, Optional
from config import (
    DEVICE,
    MODEL_PATH,
    VOCAB_PATH,
    MERGES_PATH,
    MAX_LEN,
    EMBED_DIM,
    NUM_LAYERS,
    NUM_HEADS,
    FF_DIM,
    USER_TOKEN,
    ASSISTANT_TOKEN,
    EOS_TOKEN,
)
from tokenizer import BPETokenizer
from model import VietnameseTransformerLM


def _strip_module_prefix(state_dict):
    """Bỏ tiền tố 'module.' nếu state_dict được lưu từ DataParallel."""
    new_state_dict = {}
    for k, v in state_dict.items():
        name = k[7:] if k.startswith("module.") else k
        new_state_dict[name] = v
    return new_state_dict


def load_model_and_tokenizer(
    model_path=MODEL_PATH,
    vocab_path=VOCAB_PATH,
    merges_path=MERGES_PATH,
):
    """Tải model và tokenizer đã lưu."""
    for path, name in [(vocab_path, "vocab"), (merges_path, "merges"), (model_path, "model")]:
        if not os.path.exists(path):
            raise FileNotFoundError(f"Không tìm thấy file {name}: {path}")

    tokenizer = BPETokenizer.load(vocab_path, merges_path)
    vocab_size = len(tokenizer) if hasattr(tokenizer, "__len__") else len(tokenizer.vocab)

    checkpoint = torch.load(model_path, map_location=DEVICE, weights_only=False)
    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        state_dict = checkpoint["model_state_dict"]
        ckpt_cfg = checkpoint.get("config", {})
    else:
        state_dict = checkpoint
        ckpt_cfg = {}

    embed_dim = ckpt_cfg.get("embed_dim", EMBED_DIM)
    num_layers = ckpt_cfg.get("num_layers", NUM_LAYERS)
    num_heads = ckpt_cfg.get("num_heads", NUM_HEADS)
    ff_dim = ckpt_cfg.get("ff_dim", FF_DIM)
    max_len = ckpt_cfg.get("max_len", MAX_LEN)

    model = VietnameseTransformerLM(
        vocab_size=vocab_size,
        embed_dim=embed_dim,
        num_layers=num_layers,
        num_heads=num_heads,
        ff_dim=ff_dim,
        max_len=max_len,
        dropout=0.0,
    )
    model.to(DEVICE)

    state_dict = _strip_module_prefix(state_dict)
    model.load_state_dict(state_dict)

    model.eval()
    print("Model và tokenizer đã tải xong.")
    return model, tokenizer


def build_prompt(history: List[Dict[str, str]], user_input: str) -> str:
    """
    Xây dựng chuỗi đầu vào cho mô hình từ lịch sử hội thoại.
    Mỗi phần tử trong history: {"user": str, "assistant": str}.
    Kết thúc bằng phần mở đầu của Trợ lý cho lượt hiện tại.
    """
    parts = []
    for turn in history:
        parts.append(f"{USER_TOKEN} {turn['user']}")
        parts.append(f"{ASSISTANT_TOKEN} {turn['assistant']}{EOS_TOKEN}")
    parts.append(f"{USER_TOKEN} {user_input}")
    parts.append(f"{ASSISTANT_TOKEN} ")
    return "\n".join(parts)


def trim_history(history: List[Dict[str, str]], tokenizer: BPETokenizer, max_len: int, user_input: str):
    """Cắt bớt lượt cũ nhất nếu tổng độ dài vượt quá max_len."""
    while history:
        trial = build_prompt(history, user_input)
        ids = tokenizer.encode(trial)
        if len(ids) <= max_len:
            break
        history.pop(0)  # xóa lượt cũ nhất
    return history


def generate_text(
    model,
    tokenizer,
    prompt: str,
    max_new_tokens=80,
    temperature=0.55,
    top_k=40,
    top_p=0.9,
    repetition_penalty=1.2,
):
    """
    Sinh văn bản tiếp nối từ prompt (đã bao gồm Chat Template).
    Chỉ trả về phần token MỚI sinh (không bao gồm prompt).
    Dừng khi gặp <eos> hoặc chuỗi "NguoiDung:".
    """
    model.eval()

    input_ids = tokenizer.encode(prompt)
    if not input_ids:
        raise ValueError("Prompt rỗng và tokenizer không encode được.")

    input_tensor = torch.tensor([input_ids], dtype=torch.long, device=DEVICE)
    generated = []

    eos_id = tokenizer.vocab.get("<eos>")
    user_token_id = None
    # Tìm ID của "NguoiDung:" (nếu có trong vocab) để dừng sớm khi model bắt đầu lượt user mới
    if "NguoiDung:" in tokenizer.vocab:
        user_token_id = tokenizer.vocab["NguoiDung:"]

    with torch.no_grad():
        for _ in range(max_new_tokens):
            if input_tensor.size(1) > MAX_LEN:
                input_tensor = input_tensor[:, -MAX_LEN:]

            logits = model(input_tensor)
            next_token_logits = logits[0, -1, :].clone()

            if temperature <= 0:
                next_token = torch.argmax(next_token_logits, dim=-1).item()
            else:
                next_token_logits = next_token_logits / temperature

                # Repetition Penalty
                if repetition_penalty > 1.0 and len(generated) > 0:
                    for token in set(generated):
                        next_token_logits[token] /= repetition_penalty

                # Top-k
                if top_k is not None and top_k > 0:
                    k = min(top_k, next_token_logits.size(-1))
                    values, indices = torch.topk(next_token_logits, k)
                    filtered = torch.full_like(next_token_logits, float("-inf"))
                    filtered[indices] = values
                    next_token_logits = filtered

                # Top-p (nucleus)
                if top_p is not None and 0.0 < top_p < 1.0:
                    sorted_logits, sorted_indices = torch.sort(next_token_logits, descending=True)
                    cumulative_probs = torch.cumsum(torch.softmax(sorted_logits, dim=-1), dim=-1)
                    sorted_indices_to_remove = cumulative_probs > top_p
                    sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
                    sorted_indices_to_remove[..., 0] = False
                    indices_to_remove = sorted_indices[sorted_indices_to_remove]
                    next_token_logits[indices_to_remove] = float("-inf")

                probs = torch.softmax(next_token_logits, dim=-1)
                next_token = torch.multinomial(probs, num_samples=1).item()

            generated.append(next_token)
            next_tensor = torch.tensor([[next_token]], dtype=torch.long, device=DEVICE)
            input_tensor = torch.cat([input_tensor, next_tensor], dim=1)

            # Dừng khi gặp <eos>
            if eos_id is not None and next_token == eos_id:
                break
            # Dừng khi model bắt đầu lượt người dùng mới
            if user_token_id is not None and next_token == user_token_id:
                break

    return tokenizer.decode(generated)


def chat(model, tokenizer):
    """Vòng lặp chat tương tác multi-turn."""
    print("\n=== AI NÓI CHUYỆN TIẾNG VIỆT (SFT / CPU/GPU) ===")
    print("Nhập 'exit' hoặc 'quit' để thoát.")
    print("Nhập 'clear' để xóa lịch sử hội thoại.\n")

    history: List[Dict[str, str]] = []

    while True:
        try:
            user_input = input("Bạn: ").strip()
            if user_input.lower() in ("exit", "quit"):
                print("Tạm biệt!")
                break
            if user_input.lower() == "clear":
                history = []
                print("--- Đã xóa lịch sử hội thoại ---\n")
                continue
            if not user_input:
                continue

            # Chuẩn bị prompt với lịch sử
            history = trim_history(history, tokenizer, MAX_LEN, user_input)
            prompt = build_prompt(history, user_input)

            # Sinh phản hồi
            response = generate_text(
                model,
                tokenizer,
                prompt,
                max_new_tokens=80,
                temperature=0.55,
                top_k=40,
                top_p=0.9,
                repetition_penalty=1.2,
            )

            # Nếu model sinh kèm prefix "TroLy: " thì bỏ đi (vì decode đã không có special token)
            response = response.strip()
            if response.startswith("TroLy:"):
                response = response[len("TroLy:"):].strip()
            if response.startswith("ASSISTANT_TOKEN"):
                response = response[len("ASSISTANT_TOKEN"):].strip()

            print(f"AI: {response}\n")

            # Lưu vào lịch sử
            history.append({"user": user_input, "assistant": response})

        except KeyboardInterrupt:
            print("\nTạm biệt!")
            break
        except Exception as e:
            print(f"Lỗi: {e}")


if __name__ == "__main__":
    model, tokenizer = load_model_and_tokenizer()
    chat(model, tokenizer)
