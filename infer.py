import argparse
from typing import Dict, List

import torch

from config import DataConfig, ModelConfig, SFTTrainConfig, SYSTEM_PROMPT
from model import VietMiniLLM
from tokenizer import VietTokenizer


def load_chat_model(ckpt_path: str, device: torch.device) -> VietMiniLLM:
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    mcfg = ModelConfig(**ckpt.get("model_config", {}))
    mcfg.dropout = 0.0
    model = VietMiniLLM(mcfg).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model


def trim_history_to_fit(
    tok: VietTokenizer, history: List[Dict[str, str]], max_prompt_tokens: int
) -> List[Dict[str, str]]:
    """Giữ system prompt và cắt bớt lượt hội thoại cũ nhất nếu vượt quá 512 tokens."""
    while len(history) > 2:
        ids = tok.format_chat_prompt(history)
        if len(ids) <= max_prompt_tokens:
            return history
        # Xóa 1 cặp user + assistant cũ nhất (sau system prompt ở index 0)
        history.pop(1)
        if len(history) > 1 and history[1]["role"] == "assistant":
            history.pop(1)
    return history


def chat_loop(
    ckpt_path: str,
    tokenizer_path: str,
    max_new_tokens: int = 192,
    temperature: float = 0.7,
    top_k: int = 40,
    top_p: float = 0.9,
):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = VietTokenizer(tokenizer_path)
    model = load_chat_model(ckpt_path, device)

    history: List[Dict[str, str]] = [{"role": "system", "content": SYSTEM_PROMPT}]
    print("=" * 60)
    print("VietMini 70M Chatbot đã sẵn sàng! (gõ 'reset' để làm mới, 'exit' để thoát)")
    print("=" * 60)

    while True:
        try:
            user_input = input("\nBạn: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nTạm biệt!")
            break

        if not user_input:
            continue
        if user_input.lower() in ("exit", "quit", "thoát"):
            print("Tạm biệt!")
            break
        if user_input.lower() == "reset":
            history = [{"role": "system", "content": SYSTEM_PROMPT}]
            print("[Đã làm mới cuộc trò chuyện]")
            continue

        history.append({"role": "user", "content": user_input})
        history = trim_history_to_fit(tok, history, max_prompt_tokens=model.cfg.max_seq_len - max_new_tokens)

        prompt_ids = tok.format_chat_prompt(history)
        input_tensor = torch.tensor([prompt_ids], dtype=torch.long, device=device)

        print("Bot: ", end="", flush=True)
        generated_ids: List[int] = []
        printed_len = 0

        for tid in model.generate_stream(
            input_tensor,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            stop_token_ids=[tok.im_end_id, tok.eos_id],
        ):
            generated_ids.append(tid)
            full_text = tok.decode(generated_ids, skip_special_tokens=True)
            # Đợi đủ byte UTF-8 để không in lỗi ký tự dấu tiếng Việt
            if not full_text.endswith("\ufffd"):
                chunk = full_text[printed_len:]
                if chunk:
                    print(chunk, end="", flush=True)
                    printed_len = len(full_text)

        final_reply = tok.decode(generated_ids, skip_special_tokens=True).strip()
        if printed_len < len(final_reply):
            print(final_reply[printed_len:], end="", flush=True)
        print()

        history.append({"role": "assistant", "content": final_reply})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", type=str, default=f"{SFTTrainConfig.out_dir}/best.pt")
    parser.add_argument("--tokenizer", type=str, default=DataConfig.tokenizer_path)
    parser.add_argument("--max_new_tokens", type=int, default=192)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top_k", type=int, default=40)
    parser.add_argument("--top_p", type=float, default=0.9)
    args = parser.parse_args()

    chat_loop(
        ckpt_path=args.ckpt,
        tokenizer_path=args.tokenizer,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_k=args.top_k,
        top_p=args.top_p,
    )
    
