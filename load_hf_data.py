"""
Tải và chuẩn hóa dữ liệu hội thoại tiếng Việt từ 3 bộ dataset mở trên Hugging Face.
Không cần token, không cần xin quyền.

Format đầu ra (khớp với data_gen.py / train.py):
    {"user": "...", "assistant": "...", "_cat": "hf_selfchat" | "hf_alpaca_multi" | "hf_alpaca"}

Cách dùng:
    python load_hf_data.py                      # tải hết, lưu data/hf_corpus.jsonl
    python load_hf_data.py --only selfchat      # chỉ tải 1 bộ
    python load_hf_data.py --merge data/corpus.jsonl   # gộp chung với corpus sinh sẵn
"""

import argparse
import json
import os
import random
import sys

try:
    from datasets import load_dataset
    _HF_AVAILABLE = True
except ImportError:
    _HF_AVAILABLE = False

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
OUT_PATH = os.path.join(DATA_DIR, "hf_corpus.jsonl")

DATASETS = {
    "selfchat": "bkai-foundation-models/vi-self-chat-sharegpt-format",
    "alpaca_multi": "5CD-AI/Vietnamese-Multi-turn-Chat-Alpaca",
    "alpaca": "bkai-foundation-models/vi-alpaca",
}


def _safe_get(row, key, default=""):
    try:
        return row.get(key, default) or default
    except Exception:
        return default


def load_selfchat():
    """bkai-foundation-models/vi-self-chat-sharegpt-format (~30.4k hội thoại nhiều lượt)."""
    samples = []
    ds = load_dataset(DATASETS["selfchat"], split="train")
    for row in ds:
        conv = _safe_get(row, "conversations", [])
        if not isinstance(conv, list):
            continue
        for i in range(0, len(conv) - 1, 2):
            if conv[i].get("from") == "user" and conv[i + 1].get("from") == "assistant":
                samples.append({
                    "user": conv[i].get("value", "").strip(),
                    "assistant": conv[i + 1].get("value", "").strip(),
                    "_cat": "hf_selfchat",
                })
    print(f"[selfchat] {len(samples)} cặp hỏi-đáp")
    return samples


def load_alpaca_multi():
    """5CD-AI/Vietnamese-Multi-turn-Chat-Alpaca (~12.7k hội thoại nhiều lượt)."""
    samples = []
    ds = load_dataset(DATASETS["alpaca_multi"], split="train")
    for row in ds:
        conv = _safe_get(row, "conversations", [])
        if not isinstance(conv, list):
            continue
        for i in range(0, len(conv) - 1, 2):
            if conv[i].get("from") == "user" and conv[i + 1].get("from") == "assistant":
                samples.append({
                    "user": conv[i].get("value", "").strip(),
                    "assistant": conv[i + 1].get("value", "").strip(),
                    "_cat": "hf_alpaca_multi",
                })
    print(f"[alpaca_multi] {len(samples)} cặp hỏi-đáp")
    return samples


def load_alpaca():
    """bkai-foundation-models/vi-alpaca (~50k mẫu hỏi-đáp & hướng dẫn, 1 lượt)."""
    samples = []
    ds = load_dataset(DATASETS["alpaca"], split="train")
    for row in ds:
        instr = _safe_get(row, "instruction").strip()
        inp = _safe_get(row, "input").strip()
        out = _safe_get(row, "output").strip()
        if not out:
            continue
        user = f"{instr}\n{inp}" if inp else instr
        if not user:
            continue
        samples.append({
            "user": user,
            "assistant": out,
            "_cat": "hf_alpaca",
        })
    print(f"[alpaca] {len(samples)} mẫu")
    return samples


def load_hf_datasets(only=None):
    """
    Tải và chuẩn hóa 3 bộ dataset HF về format {"user","assistant","_cat"}.
    only: None (tất cả) hoặc một trong {"selfchat","alpaca_multi","alpaca"}.
    """
    if not _HF_AVAILABLE:
        raise ImportError("Cần cài datasets: pip install datasets")

    loaders = {
        "selfchat": load_selfchat,
        "alpaca_multi": load_alpaca_multi,
        "alpaca": load_alpaca,
    }

    if only is not None:
        if only not in loaders:
            raise ValueError(f"--only phải là một trong: {', '.join(loaders)}")
        return loaders[only]()

    samples = []
    for name in ("selfchat", "alpaca_multi", "alpaca"):
        samples.extend(loaders[name]())
    print(f"TỔNG: {len(samples)} mẫu từ 3 dataset HF.")
    return samples


def save_jsonl(samples, path=OUT_PATH):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for s in samples:
            f.write(json.dumps(s, ensure_ascii=False) + "\n")
    print(f"Đã lưu {len(samples)} mẫu vào {path}")
    return path


def load_jsonl(path):
    samples = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                samples.append(json.loads(line))
    return samples


def merge_jsonl(paths, output_path, shuffle=True, seed=42):
    """
    Gộp nhiều file JSONL thành một file duy nhất (dùng để ghép corpus data_gen + corpus HF).
    """
    all_samples = []
    for p in paths:
        if not os.path.exists(p):
            print(f"Bỏ qua (không tồn tại): {p}")
            continue
        all_samples.extend(load_jsonl(p))
        print(f"  + {p}: đã đọc")

    if shuffle:
        rng = random.Random(seed)
        rng.shuffle(all_samples)

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        for s in all_samples:
            f.write(json.dumps(s, ensure_ascii=False) + "\n")
    print(f"Đã gộp {len(all_samples)} mẫu vào {output_path}")
    return output_path


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Tải dữ liệu hội thoại tiếng Việt từ Hugging Face")
    ap.add_argument("--only", choices=list(DATASETS.keys()), default=None,
                    help="Chỉ tải 1 bộ dataset (mặc định: tải hết)")
    ap.add_argument("-o", "--output", default=OUT_PATH, help="file JSONL đầu ra")
    ap.add_argument("--merge", nargs="+", default=None,
                    help="Gộp thêm các file JSONL khác (ví dụ corpus data_gen) vào đầu ra")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    if not _HF_AVAILABLE:
        print("Lỗi: chưa cài thư viện 'datasets'. Chạy: pip install datasets")
        sys.exit(1)

    samples = load_hf_datasets(only=args.only)

    if args.merge:
        # Gộp corpus HF với corpus đã có (data_gen, v.v.)
        paths = [args.output] if not args.merge else list(args.merge)
        # Lưu tạm corpus HF rồi gộp
        tmp_hf = args.output + ".tmp_hf"
        save_jsonl(samples, tmp_hf)
        merge_jsonl([tmp_hf] + args.merge, args.output, shuffle=True, seed=args.seed)
        os.remove(tmp_hf)
    else:
        save_jsonl(samples, args.output)
