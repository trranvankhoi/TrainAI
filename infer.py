import argparse
import json
import os
import re
from fractions import Fraction
from typing import Dict, List, Optional

import torch
from tqdm import tqdm

from config import DataConfig, ModelConfig, SFTTrainConfig, SYSTEM_PROMPT
from model import VietMathLLM
from tokenizer import MathTokenizer


def load_math_model(ckpt_path: str, device: torch.device) -> VietMathLLM:
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"Không tìm thấy checkpoint tại '{ckpt_path}'.")
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    mcfg = ModelConfig(**ckpt.get("model_config", {}))
    mcfg.dropout = 0.0
    model = VietMathLLM(mcfg).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model


def normalize_number_str(raw: str) -> Optional[str]:
    s = raw.strip().replace(" ", "")
    m = re.search(r"-?\d[\d.,]*(?:/\d+)?", s)
    if not m:
        return None
    val = m.group(0)
    # Xử lý dấu phẩy hàng nghìn (vd 1,200) vs dấu thập phân (vd 3,5)
    if "," in val and "." not in val:
        if re.fullmatch(r"-?\d{1,3}(?:,\d{3})+", val):
            val = val.replace(",", "")
        else:
            val = val.replace(",", ".")
    elif "," in val and "." in val:
        val = val.replace(",", "")
    return val


def extract_answer(text: str) -> Optional[str]:
    m = re.findall(r"Đáp số\s*:\s*([^\n]+)", text, re.IGNORECASE)
    if m:
        return normalize_number_str(m[-1])
    nums = re.findall(r"-?\d[\d.,]*(?:/\d+)?", text)
    return normalize_number_str(nums[-1]) if nums else None


def answers_match(pred: Optional[str], gold: str) -> bool:
    if pred is None:
        return False
    gold_clean = normalize_number_str(gold)
    if gold_clean is None:
        return pred == gold.strip()
    if pred == gold_clean:
        return True
    try:
        return abs(float(Fraction(pred)) - float(Fraction(gold_clean))) < 1e-4
    except Exception:
        return False


def solve_one(
    model: VietMathLLM,
    tok: MathTokenizer,
    question: str,
    device: torch.device,
    max_new_tokens: int = 320,
    temperature: float = 0.0,
    stream_print: bool = False,
) -> str:
    messages: List[Dict[str, str]] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": question.strip()},
    ]
    prompt_ids = tok.format_chat_prompt(messages)
    input_tensor = torch.tensor([prompt_ids], dtype=torch.long, device=device)

    generated_ids: List[int] = []
    printed_len = 0

    for tid in model.generate_stream(
        input_tensor,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        stop_token_ids=[tok.im_end_id, tok.eos_id],
    ):
        generated_ids.append(tid)
        if stream_print:
            full_text = tok.decode(generated_ids, skip_special_tokens=True)
            if not full_text.endswith("\ufffd"):
                chunk = full_text[printed_len:]
                if chunk:
                    print(chunk, end="", flush=True)
                    printed_len = len(full_text)

    reply = tok.decode(generated_ids, skip_special_tokens=True).strip()
    if stream_print and printed_len < len(reply):
        print(reply[printed_len:], end="", flush=True)
    return reply


def run_eval(ckpt_path: str, tokenizer_path: str, eval_path: str, limit: int = 200):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = MathTokenizer(tokenizer_path)
    model = load_math_model(ckpt_path, device)

    with open(eval_path, "r", encoding="utf-8") as f:
        items = [json.loads(line) for line in f][:limit]

    stats: Dict[str, List[int]] = {}
    correct = 0

    for item in tqdm(items, desc="Evaluating Math Accuracy"):
        src = item.get("source", "all")
        stats.setdefault(src, [0, 0])
        reply = solve_one(model, tok, item["question"], device, temperature=0.0, stream_print=False)
        pred = extract_answer(reply)
        ok = answers_match(pred, item["answer"])
        stats[src][0] += int(ok)
        stats[src][1] += 1
        correct += int(ok)

    print("\n" + "=" * 50)
    print(f"TỔNG KẾT ĐỘ CHÍNH XÁC: {correct}/{len(items)} ({100.0 * correct / max(1, len(items)):.2f}%)")
    for src, (c, tot) in stats.items():
        print(f"  - {src}: {c}/{tot} ({100.0 * c / max(1, tot):.2f}%)")
    print("=" * 50)


def interactive_loop(ckpt_path: str, tokenizer_path: str, temperature: float):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = MathTokenizer(tokenizer_path)
    model = load_math_model(ckpt_path, device)

    print("=" * 60)
    print("VietMath 70M đã sẵn sàng giải toán! (gõ 'exit' để thoát)")
    print("=" * 60)

    while True:
        try:
            q = input("\nĐề bài: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nTạm biệt!")
            break
        if not q:
            continue
        if q.lower() in ("exit", "quit", "thoát"):
            print("Tạm biệt!")
            break

        print()
        solve_one(model, tok, q, device, temperature=temperature, stream_print=True)
        print()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", type=str, default=f"{SFTTrainConfig.out_dir}/best.pt")
    parser.add_argument("--tokenizer", type=str, default=DataConfig.tokenizer_path)
    parser.add_argument("--eval", action="store_true", help="Chấm điểm Exact Match trên math_eval.jsonl")
    parser.add_argument("--eval_file", type=str, default=DataConfig.math_eval_jsonl)
    parser.add_argument("--eval_limit", type=int, default=200)
    parser.add_argument("--question", type=str, default="", help="Giải nhanh 1 bài toán truyền từ dòng lệnh")
    parser.add_argument("--temperature", type=float, default=0.0)
    args = parser.parse_args()

    if args.eval:
        run_eval(args.ckpt, args.tokenizer, args.eval_file, limit=args.eval_limit)
    elif args.question:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        tok = MathTokenizer(args.tokenizer)
        model = load_math_model(args.ckpt, device)
        solve_one(model, tok, args.question, device, temperature=args.temperature, stream_print=True)
        print()
    else:
        interactive_loop(args.ckpt, args.tokenizer, temperature=args.temperature)
