import argparse
import os
import random
import re
from typing import Dict, Iterator, List, Tuple

import numpy as np
from datasets import load_dataset
from tqdm import tqdm

from config import DataConfig, ModelConfig, SYSTEM_PROMPT
from tokenizer import VietTokenizer

# ==============================================================================
# 1. BỘ SINH DỮ LIỆU TỔNG HỢP BẰNG TEMPLATE & RULE PYTHON (TIẾNG VIỆT)
# ==============================================================================

VIETNAM_FACTS: List[Tuple[str, str]] = [
    ("Thủ đô của Việt Nam là gì?", "Thủ đô của Việt Nam là Hà Nội."),
    ("Thành phố nào đông dân nhất Việt Nam?", "Thành phố Hồ Chí Minh là đô thị đông dân nhất và là trung tâm kinh tế lớn nhất Việt Nam."),
    ("Đỉnh núi cao nhất Việt Nam tên là gì?", "Đỉnh Fansipan thuộc dãy Hoàng Liên Sơn (Lào Cai) là đỉnh núi cao nhất Việt Nam với độ cao 3.147,3 mét."),
    ("Ngày Quốc khánh Việt Nam là ngày nào?", "Ngày Quốc khánh nước Cộng hòa xã hội chủ nghĩa Việt Nam là ngày 2 tháng 9 hằng năm."),
    ("Sông Mê Kông chảy vào Việt Nam gọi là gì?", "Đoạn sông Mê Kông chảy qua lãnh thổ Việt Nam được gọi là sông Cửu Long."),
    ("Việt Nam có bao nhiêu tỉnh thành?", "Tính theo đơn vị hành chính cấp tỉnh trước đợt sáp nhập mới, Việt Nam có 63 tỉnh và thành phố trực thuộc trung ương (gồm 58 tỉnh và 5 thành phố trực thuộc trung ương)."),
    ("Vịnh Hạ Long nằm ở tỉnh nào?", "Vịnh Hạ Long nằm ở tỉnh Quảng Ninh, miền Bắc Việt Nam."),
    ("Truyện Kiều do ai sáng tác?", "Truyện Kiều (Đoạn trường tân thanh) là kiệt tác của đại thi hào Nguyễn Du."),
    ("Quốc hoa của Việt Nam thường được nhắc đến là hoa gì?", "Hoa sen thường được xem là quốc hoa biểu trưng cho vẻ đẹp và tinh thần của người Việt Nam."),
    ("Đơn vị tiền tệ của Việt Nam là gì?", "Đơn vị tiền tệ chính thức của Việt Nam là Đồng Việt Nam (ký hiệu: VND hoặc ₫)."),
]

GREETINGS_USER = [
    "Xin chào", "Chào bạn", "Hello", "Hi bot", "Chào buổi sáng", "Bạn ơi",
    "Có ai ở đó không?", "Rất vui được gặp bạn", "Bạn tên là gì?", "Bạn là ai thế?",
]

GREETINGS_ASSISTANT = [
    "Xin chào! Mình là VietMini, trợ lý AI tiếng Việt. Mình có thể giúp gì cho bạn hôm nay?",
    "Chào bạn! Rất vui được trò chuyện cùng bạn. Bạn cần mình hỗ trợ vấn đề gì?",
    "Chào bạn! Mình là VietMini. Bạn cứ đặt câu hỏi nhé, mình sẽ cố gắng trả lời ngắn gọn và chính xác nhất.",
]

UNKNOWN_REALTIME_QUESTIONS = [
    "Hôm nay thời tiết Hà Nội thế nào?",
    "Giá vàng SJC lúc này bao nhiêu?",
    "Tỷ số trận bóng đá tối qua là bao nhiêu?",
    "Ngày mai trời có mưa không?",
    "Bây giờ đang là mấy giờ?",
    "Chứng khoán hôm nay tăng hay giảm?",
]

UNKNOWN_REPLIES = [
    "Xin lỗi, mình là mô hình AI chạy ngoại tuyến nên không có quyền truy cập internet hay dữ liệu thời gian thực để biết thông tin này.",
    "Mình không thể tra cứu thời gian, thời tiết hoặc tin tức trực tiếp hiện tại vì mình không được kết nối internet.",
]


def generate_math_qa(rng: random.Random) -> Tuple[str, str]:
    op = rng.choice(["+", "-", "*", "//", "pct", "cmp"])
    a = rng.randint(1, 500)
    b = rng.randint(1, 100)

    if op == "+":
        q = rng.choice([f"{a} + {b} bằng bao nhiêu?", f"Tính tổng của {a} và {b}.", f"Cho mình hỏi {a} cộng {b} ra mấy?"])
        ans = f"{a} + {b} = {a + b}."
    elif op == "-":
        if a < b:
            a, b = b, a
        q = rng.choice([f"{a} - {b} bằng bao nhiêu?", f"Lấy {a} trừ đi {b} thì được mấy?"])
        ans = f"{a} - {b} = {a - b}."
    elif op == "*":
        a = rng.randint(2, 50)
        b = rng.randint(2, 30)
        q = rng.choice([f"{a} nhân {b} bằng mấy?", f"Tính tích {a} * {b}."])
        ans = f"{a} × {b} = {a * b}."
    elif op == "//":
        b = rng.randint(2, 20)
        res = rng.randint(2, 40)
        a = b * res
        q = rng.choice([f"{a} chia {b} bằng bao nhiêu?", f"Tính {a} / {b}."])
        ans = f"{a} chia {b} bằng {res}."
    elif op == "pct":
        pct = rng.choice([10, 20, 25, 50, 75])
        base = rng.randint(1, 50) * 20
        val = (base * pct) // 100
        q = f"{pct}% của {base} là bao nhiêu?"
        ans = f"{pct}% của {base} là {base} × {pct}/100 = {val}."
    else:
        q = f"Giữa {a} và {b}, số nào lớn hơn?"
        if a > b:
            ans = f"Số {a} lớn hơn số {b}."
        elif a < b:
            ans = f"Số {b} lớn hơn số {a}."
        else:
            ans = f"Hai số {a} và {b} bằng nhau."
    return q, ans


def generate_string_qa(rng: random.Random) -> Tuple[str, str]:
    words = ["Việt Nam", "Hà Nội", "trí tuệ nhân tạo", "học máy", "lập trình", "mùa thu", "cà phê sữa đá", "bánh mì"]
    w = rng.choice(words)
    task = rng.choice(["len", "upper", "even_odd", "reverse_word"])
    if task == "len":
        return (
            f"Cụm từ \"{w}\" có bao nhiêu ký tự (tính cả dấu cách)?",
            f"Cụm từ \"{w}\" có {len(w)} ký tự.",
        )
    if task == "upper":
        return (
            f"Hãy viết hoa toàn bộ cụm từ \"{w}\".",
            f"Dạng viết hoa là: {w.upper()}",
        )
    if task == "even_odd":
        n = rng.randint(1, 9999)
        kind = "số chẵn" if n % 2 == 0 else "số lẻ"
        return (
            f"Số {n} là số chẵn hay số lẻ?",
            f"Số {n} là {kind} vì {n} {'chia hết' if n % 2 == 0 else 'không chia hết'} cho 2.",
        )
    # reverse_word
    parts = w.split()
    rev = " ".join(reversed(parts))
    return (
        f"Đảo ngược thứ tự các từ trong cụm \"{w}\" sẽ thành gì?",
        f"Khi đảo ngược thứ tự các từ, ta được: \"{rev}\".",
    )


def generate_synthetic_sft_conversations(num_samples: int, seed: int = 42) -> List[List[Dict[str, str]]]:
    rng = random.Random(seed)
    conversations: List[List[Dict[str, str]]] = []

    for _ in range(num_samples):
        msgs = [{"role": "system", "content": SYSTEM_PROMPT}]
        pattern = rng.random()

        if pattern < 0.18:
            # Chào hỏi + 1 lượt hỏi thêm
            msgs.append({"role": "user", "content": rng.choice(GREETINGS_USER)})
            msgs.append({"role": "assistant", "content": rng.choice(GREETINGS_ASSISTANT)})
            if rng.random() < 0.6:
                q, a = generate_math_qa(rng)
                msgs.append({"role": "user", "content": q})
                msgs.append({"role": "assistant", "content": a})
        elif pattern < 0.48:
            # Toán học 1-2 lượt
            q, a = generate_math_qa(rng)
            msgs.append({"role": "user", "content": q})
            msgs.append({"role": "assistant", "content": a})
            if rng.random() < 0.4:
                msgs.append({"role": "user", "content": "Cảm ơn bạn nhé!"})
                msgs.append({"role": "assistant", "content": "Không có chi! Nếu cần tính thêm gì bạn cứ hỏi nhé."})
        elif pattern < 0.72:
            # Kiến thức Việt Nam
            q, a = rng.choice(VIETNAM_FACTS)
            msgs.append({"role": "user", "content": q})
            msgs.append({"role": "assistant", "content": a})
        elif pattern < 0.88:
            # Xử lý ngôn ngữ / logic đơn giản
            q, a = generate_string_qa(rng)
            msgs.append({"role": "user", "content": q})
            msgs.append({"role": "assistant", "content": a})
        else:
            # Từ chối trung thực khi không biết
            msgs.append({"role": "user", "content": rng.choice(UNKNOWN_REALTIME_QUESTIONS)})
            msgs.append({"role": "assistant", "content": rng.choice(UNKNOWN_REPLIES)})

        conversations.append(msgs)

    return conversations


def generate_synthetic_pretrain_texts(num_docs: int, seed: int = 42) -> Iterator[str]:
    rng = random.Random(seed)
    for _ in range(num_docs):
        r = rng.random()
        if r < 0.4:
            q, a = generate_math_qa(rng)
            yield f"Bài toán: {q}\nLời giải: {a}"
        elif r < 0.7:
            q, a = rng.choice(VIETNAM_FACTS)
            yield f"Kiến thức phổ thông: {q} {a}"
        else:
            q, a = generate_string_qa(rng)
            yield f"Câu hỏi: {q}\nTrả lời: {a}"


# ==============================================================================
# 2. XÂY DỰNG DỮ LIỆU PRETRAIN (~2 TỶ TOKEN -> .BIN UINT16)
# ==============================================================================

def is_clean_vietnamese_text(text: str) -> bool:
    if len(text) < 80:
        return False
    # Lọc văn bản toàn ký tự rác / URL spam
    alpha_chars = sum(c.isalpha() for c in text)
    if alpha_chars / max(len(text), 1) < 0.55:
        return False
    return True


def stream_pretrain_texts(synthetic_docs: int) -> Iterator[str]:
    # 1. Nguồn tổng hợp Python
    yield from generate_synthetic_pretrain_texts(synthetic_docs)

    # 2. Wikipedia tiếng Việt (~1.29M bài)
    try:
        print("[DataGen] Đang stream wikimedia/wikipedia (20231101.vi)...")
        wiki_ds = load_dataset("wikimedia/wikipedia", "20231101.vi", split="train", streaming=True)
        for row in wiki_ds:
            text = (row.get("text") or "").strip()
            if is_clean_vietnamese_text(text):
                yield text
    except Exception as e:
        print(f"[DataGen] Cảnh báo Wikipedia: {e}")

    # 3. FineWeb-2 tiếng Việt (61M+ tài liệu -> đủ dư cho 2 tỷ token)
    try:
        print("[DataGen] Đang stream HuggingFaceFW/fineweb-2 (vie_Latn)...")
        fw_ds = load_dataset("HuggingFaceFW/fineweb-2", name="vie_Latn", split="train", streaming=True)
        for row in fw_ds:
            text = re.sub(r"\n{3,}", "\n\n", (row.get("text") or "").strip())
            if is_clean_vietnamese_text(text):
                yield text
    except Exception as e:
        print(f"[DataGen] Cảnh báo FineWeb-2: {e}")


def build_pretrain_bin(cfg: DataConfig, target_tokens: int) -> None:
    os.makedirs(os.path.dirname(cfg.pretrain_train_bin), exist_ok=True)
    tok = VietTokenizer(cfg.tokenizer_path)

    val_target = min(cfg.val_pretrain_tokens, max(1_000_000, target_tokens // 100))
    train_target = target_tokens - val_target

    print(f"[DataGen] Bắt đầu tạo pretrain binary:")
    print(f"  - Train target: {train_target:,} tokens -> {cfg.pretrain_train_bin}")
    print(f"  - Val target:   {val_target:,} tokens -> {cfg.pretrain_val_bin}")

    batch_texts: List[str] = []
    batch_size = 512
    val_written = 0
    train_written = 0

    pbar = tqdm(total=target_tokens, unit="tok", desc="Tokenizing 2B pretrain")

    with open(cfg.pretrain_val_bin, "wb") as f_val, open(cfg.pretrain_train_bin, "wb") as f_train:
        for text in stream_pretrain_texts(cfg.synthetic_pretrain_docs):
            batch_texts.append(text)
            if len(batch_texts) < batch_size:
                continue

            encoded_list = tok.encode_batch(batch_texts, add_eos=True)
            batch_texts.clear()
            flat = [tid for seq in encoded_list for tid in seq]
            arr = np.asarray(flat, dtype=np.uint16)

            if val_written < val_target:
                need = val_target - val_written
                take = arr[:need]
                take.tofile(f_val)
                val_written += len(take)
                pbar.update(len(take))
                arr = arr[need:]

            if len(arr) > 0 and train_written < train_target:
                need = train_target - train_written
                take = arr[:need]
                take.tofile(f_train)
                train_written += len(take)
                pbar.update(len(take))

            if train_written >= train_target and val_written >= val_target:
                break

        # Flush phần còn dư nếu chưa đủ target
        if batch_texts and (train_written < train_target or val_written < val_target):
            encoded_list = tok.encode_batch(batch_texts, add_eos=True)
            arr = np.asarray([tid for seq in encoded_list for tid in seq], dtype=np.uint16)
            if val_written < val_target:
                take = arr[: val_target - val_written]
                take.tofile(f_val)
                val_written += len(take)
                arr = arr[len(take) :]
            if len(arr) > 0 and train_written < train_target:
                take = arr[: train_target - train_written]
                take.tofile(f_train)
                train_written += len(take)

    pbar.close()
    print(f"[DataGen] Hoàn tất Pretrain! Train={train_written:,} tokens, Val={val_written:,} tokens.")


# ==============================================================================
# 3. XÂY DỰNG DỮ LIỆU SFT TRÒ CHUYỆN (CHATML + LOSS MASKING)
# ==============================================================================

def normalize_hf_chat_row(row: dict) -> List[Dict[str, str]]:
    """Chuẩn hóa nhiều định dạng dataset hội thoại/alpaca trên HuggingFace về ChatML."""
    msgs: List[Dict[str, str]] = [{"role": "system", "content": SYSTEM_PROMPT}]

    # Định dạng ShareGPT / Multi-turn: cột 'conversations' hoặc 'messages'
    conv = row.get("conversations") or row.get("messages")
    if isinstance(conv, list) and len(conv) >= 2:
        for turn in conv:
            if not isinstance(turn, dict):
                continue
            raw_role = str(turn.get("from") or turn.get("role") or "").lower()
            text = str(turn.get("value") or turn.get("content") or "").strip()
            if not text:
                continue
            if raw_role in ("human", "user"):
                msgs.append({"role": "user", "content": text})
            elif raw_role in ("gpt", "assistant", "bot"):
                msgs.append({"role": "assistant", "content": text})
        if len(msgs) >= 3:
            return msgs
        return []

    # Định dạng Alpaca: instruction / input / output
    instruction = str(row.get("instruction") or "").strip()
    inp = str(row.get("input") or "").strip()
    output = str(row.get("output") or "").strip()
    if instruction and output:
        user_text = f"{instruction}\n{inp}".strip() if inp else instruction
        msgs.append({"role": "user", "content": user_text})
        msgs.append({"role": "assistant", "content": output})
        return msgs

    return []


def build_sft_data(cfg: DataConfig, max_seq_len: int = ModelConfig.max_seq_len) -> None:
    os.makedirs(os.path.dirname(cfg.sft_train_ids_bin), exist_ok=True)
    tok = VietTokenizer(cfg.tokenizer_path)

    all_conversations: List[List[Dict[str, str]]] = []

    # 1. Dữ liệu hội thoại tổng hợp bằng Python rule/template
    synth_convs = generate_synthetic_sft_conversations(cfg.synthetic_sft_samples)
    all_conversations.extend(synth_convs)
    print(f"[SFT] Đã tạo {len(synth_convs):,} hội thoại tổng hợp bằng template/rule.")

    # 2. Tải các dataset hội thoại tiếng Việt từ HuggingFace
    hf_sft_sources = [
        ("5CD-AI/Vietnamese-Multi-turn-Chat-Alpaca", "train"),
        ("bkai-foundation-models/vi-alpaca", "train"),
        ("5CD-AI/Vietnamese-alpaca-gpt4-gg-translated", "train"),
    ]

    for repo_id, split in hf_sft_sources:
        try:
            print(f"[SFT] Đang tải {repo_id}...")
            ds = load_dataset(repo_id, split=split)
            added = 0
            for row in ds:
                conv = normalize_hf_chat_row(row)
                if conv:
                    all_conversations.append(conv)
                    added += 1
            print(f"[SFT] -> Thêm {added:,} mẫu từ {repo_id}")
        except Exception as e:
            print(f"[SFT] Cảnh báo không tải được {repo_id}: {e}")

    rng = random.Random(42)
    rng.shuffle(all_conversations)

    # Tokenize và pad về đúng (N, max_seq_len) để train cực nhanh
    ids_list: List[np.ndarray] = []
    labels_list: List[np.ndarray] = []

    for conv in tqdm(all_conversations, desc="Tokenizing SFT"):
        in_ids, lbls = tok.encode_chat(conv, max_seq_len=max_seq_len)
        # Bỏ qua mẫu nếu phần trả lời assistant bị cắt hoàn toàn khỏi khung 512 tokens
        if not any(x != -100 for x in lbls):
            continue
        pad_len = max_seq_len - len(in_ids)
        if pad_len > 0:
            in_ids = in_ids + [tok.pad_id] * pad_len
            lbls = lbls + [-100] * pad_len
        ids_list.append(np.asarray(in_ids, dtype=np.uint16))
        labels_list.append(np.asarray(lbls, dtype=np.int32))

    total = len(ids_list)
    val_count = max(500, min(3000, total // 25))
    train_count = total - val_count

    ids_arr = np.stack(ids_list, axis=0)
    lbls_arr = np.stack(labels_list, axis=0)

    ids_arr[:train_count].tofile(cfg.sft_train_ids_bin)
    lbls_arr[:train_count].tofile(cfg.sft_train_labels_bin)
    ids_arr[train_count:].tofile(cfg.sft_val_ids_bin)
    lbls_arr[train_count:].tofile(cfg.sft_val_labels_bin)

    print(f"[SFT] Hoàn tất! Train={train_count:,} mẫu, Val={val_count:,} mẫu (seq_len={max_seq_len}).")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["pretrain", "sft", "all"], required=True)
    parser.add_argument("--target_tokens", type=int, default=DataConfig.target_pretrain_tokens)
    args = parser.parse_args()

    dcfg = DataConfig()
    if args.mode in ("pretrain", "all"):
        build_pretrain_bin(dcfg, target_tokens=args.target_tokens)
    if args.mode in ("sft", "all"):
        build_sft_data(dcfg, max_seq_len=ModelConfig.max_seq_len)
