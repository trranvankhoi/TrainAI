import argparse
import json
import math
import os
import random
import re
from fractions import Fraction
from typing import Dict, Iterator, List, Optional, Tuple

import numpy as np
from datasets import load_dataset
from tqdm import tqdm

from config import DataConfig, ModelConfig, SYSTEM_PROMPT
from tokenizer import MathTokenizer


# ==============================================================================
# 1. BỘ SINH BÀI TOÁN & LỜI GIẢI TỪNG BƯỚC BẰNG PYTHON (CHÍNH XÁC 100%)
# ==============================================================================

def fmt_num(x) -> str:
    if isinstance(x, Fraction):
        if x.denominator == 1:
            return str(x.numerator)
        return f"{x.numerator}/{x.denominator}"
    if isinstance(x, float):
        if abs(x - round(x)) < 1e-9:
            return str(int(round(x)))
        return f"{x:.4f}".rstrip("0").rstrip(".")
    return str(x)


def gen_pemdas(rng: random.Random) -> Tuple[str, str, str]:
    pattern = rng.randint(1, 4)
    if pattern == 1:
        a = rng.randint(10, 999)
        b = rng.randint(2, 40)
        c = rng.randint(2, 30)
        prod = b * c
        ans = a + prod
        q = f"Tính giá trị biểu thức: {a} + {b} × {c}"
        sol = (
            f"Lời giải:\n"
            f"Thực hiện phép nhân trước phép cộng:\n"
            f"- {b} × {c} = {prod}\n"
            f"- {a} + {prod} = {ans}\n"
            f"Đáp số: {ans}"
        )
        return q, sol, str(ans)

    if pattern == 2:
        a = rng.randint(20, 200)
        b = rng.randint(1, a - 1)
        c = rng.randint(2, 25)
        d = rng.randint(10, 300)
        diff = a - b
        prod = diff * c
        ans = prod + d
        q = f"Tính: ({a} - {b}) × {c} + {d}"
        sol = (
            f"Lời giải:\n"
            f"Tính trong ngoặc trước, sau đó nhân rồi cộng:\n"
            f"- {a} - {b} = {diff}\n"
            f"- {diff} × {c} = {prod}\n"
            f"- {prod} + {d} = {ans}\n"
            f"Đáp số: {ans}"
        )
        return q, sol, str(ans)

    if pattern == 3:
        c = rng.randint(2, 25)
        q_div = rng.randint(3, 50)
        b = c * q_div
        a = rng.randint(100, 900)
        d = rng.randint(2, 20)
        ans = a - q_div + d
        q = f"Tính giá trị biểu thức: {a} - {b} : {c} + {d}"
        sol = (
            f"Lời giải:\n"
            f"Thực hiện phép chia trước, sau đó tính từ trái sang phải:\n"
            f"- {b} : {c} = {q_div}\n"
            f"- {a} - {q_div} = {a - q_div}\n"
            f"- {a - q_div} + {d} = {ans}\n"
            f"Đáp số: {ans}"
        )
        return q, sol, str(ans)

    a = rng.randint(1000, 50000)
    b = rng.randint(1000, 50000)
    if rng.random() < 0.5:
        ans = a + b
        q = f"Tính tổng: {a} + {b} = ?"
        sol = f"Lời giải:\nCộng hai số theo từng hàng:\n{a} + {b} = {ans}\nĐáp số: {ans}"
    else:
        if a < b:
            a, b = b, a
        ans = a - b
        q = f"Tính hiệu: {a} - {b} = ?"
        sol = f"Lời giải:\nLấy {a} trừ {b}:\n{a} - {b} = {ans}\nĐáp số: {ans}"
    return q, sol, str(ans)


def gen_fraction(rng: random.Random) -> Tuple[str, str, str]:
    d1 = rng.randint(2, 12)
    d2 = rng.randint(2, 12)
    n1 = rng.randint(1, 15)
    n2 = rng.randint(1, 15)
    f1 = Fraction(n1, d1)
    f2 = Fraction(n2, d2)
    op = rng.choice(["+", "-", "*"])

    if op == "+":
        res = f1 + f2
        lcm = math.lcm(d1, d2)
        m1, m2 = lcm // d1, lcm // d2
        q = f"Tính tổng hai phân số (rút gọn kết quả): {n1}/{d1} + {n2}/{d2}"
        sol = (
            f"Lời giải:\n"
            f"Mẫu số chung nhỏ nhất của {d1} và {d2} là {lcm}.\n"
            f"- {n1}/{d1} = {n1*m1}/{lcm}\n"
            f"- {n2}/{d2} = {n2*m2}/{lcm}\n"
            f"Tổng là: ({n1*m1} + {n2*m2})/{lcm} = {n1*m1 + n2*m2}/{lcm}\n"
            f"Rút gọn ta được: {fmt_num(res)}\n"
            f"Đáp số: {fmt_num(res)}"
        )
        return q, sol, fmt_num(res)

    if op == "-":
        if f1 < f2:
            f1, f2 = f2, f1
            n1, d1, n2, d2 = n2, d2, n1, d1
        res = f1 - f2
        lcm = math.lcm(d1, d2)
        m1, m2 = lcm // d1, lcm // d2
        q = f"Tính hiệu hai phân số (rút gọn kết quả): {n1}/{d1} - {n2}/{d2}"
        sol = (
            f"Lời giải:\n"
            f"Quy đồng về mẫu số chung {lcm}:\n"
            f"- {n1}/{d1} - {n2}/{d2} = {n1*m1}/{lcm} - {n2*m2}/{lcm} = {n1*m1 - n2*m2}/{lcm}\n"
            f"Rút gọn ta được: {fmt_num(res)}\n"
            f"Đáp số: {fmt_num(res)}"
        )
        return q, sol, fmt_num(res)

    res = f1 * f2
    q = f"Tính tích hai phân số (rút gọn kết quả): {n1}/{d1} × {n2}/{d2}"
    sol = (
        f"Lời giải:\n"
        f"Nhân tử số với tử số, mẫu số với mẫu số:\n"
        f"({n1} × {n2}) / ({d1} × {d2}) = {n1*n2}/{d1*d2}\n"
        f"Rút gọn ta được: {fmt_num(res)}\n"
        f"Đáp số: {fmt_num(res)}"
    )
    return q, sol, fmt_num(res)


def gen_linear_equation(rng: random.Random) -> Tuple[str, str, str]:
    x = rng.randint(-20, 30)
    a = rng.choice([i for i in range(-12, 13) if i not in (0, 1, -1)])
    if rng.random() < 0.6:
        b = rng.randint(-50, 50)
        c = a * x + b
        sign_b = f"+ {b}" if b >= 0 else f"- {abs(b)}"
        rhs = c - b
        q = f"Tìm x biết: {a}x {sign_b} = {c}"
        sol = (
            f"Lời giải:\n"
            f"Ta có: {a}x {sign_b} = {c}\n"
            f"=> {a}x = {c} {'-' if b >= 0 else '+'} {abs(b)} = {rhs}\n"
            f"=> x = {rhs} : ({a}) = {x}\n"
            f"Đáp số: {x}"
        )
        return q, sol, str(x)

    c = rng.choice([i for i in range(-10, 11) if i != 0 and i != a])
    b = rng.randint(-30, 30)
    d = (a - c) * x + b
    sb = f"+ {b}" if b >= 0 else f"- {abs(b)}"
    sd = f"+ {d}" if d >= 0 else f"- {abs(d)}"
    diff_coef = a - c
    diff_const = d - b
    q = f"Giải phương trình bậc nhất: {a}x {sb} = {c}x {sd}"
    sol = (
        f"Lời giải:\n"
        f"Chuyển các hạng tử chứa x sang vế trái, hằng số sang vế phải:\n"
        f"=> ({a} - ({c}))x = {d} - ({b})\n"
        f"=> {diff_coef}x = {diff_const}\n"
        f"=> x = {diff_const} : ({diff_coef}) = {x}\n"
        f"Đáp số: {x}"
    )
    return q, sol, str(x)


def gen_word_problem(rng: random.Random) -> Tuple[str, str, str]:
    kind = rng.randint(1, 5)
    names = ["Lan", "Minh", "Hùng", "An", "Mai", "Tuấn", "Hương", "Dũng"]
    n1, n2 = rng.sample(names, 2)

    if kind == 1:
        small = rng.randint(10, 120)
        diff = rng.randint(4, 60) * 2
        big = small + diff
        total = big + small
        q = f"Tổng số sách của {n1} và {n2} là {total} quyển. {n1} có nhiều hơn {n2} là {diff} quyển. Hỏi {n1} có bao nhiêu quyển sách?"
        sol = (
            f"Lời giải:\n"
            f"Đây là bài toán tìm hai số khi biết tổng và hiệu:\n"
            f"Số sách của {n1} (số lớn) là:\n"
            f"({total} + {diff}) : 2 = {total + diff} : 2 = {big} (quyển)\n"
            f"Đáp số: {big}"
        )
        return q, sol, str(big)

    if kind == 2:
        v = rng.randint(30, 75)
        t = rng.randint(2, 8)
        s = v * t
        q = f"Một ô tô đi với vận tốc đều {v} km/giờ trong {t} giờ. Hỏi ô tô đi được quãng đường bao nhiêu ki-lô-mét?"
        sol = (
            f"Lời giải:\n"
            f"Quãng đường ô tô đi được là:\n"
            f"S = v × t = {v} × {t} = {s} (km)\n"
            f"Đáp số: {s}"
        )
        return q, sol, str(s)

    if kind == 3:
        price = rng.randint(5, 80) * 10000
        pct = rng.choice([10, 15, 20, 25, 30, 40, 50])
        disc = (price * pct) // 100
        final_p = price - disc
        q = f"Một chiếc áo có giá niêm yết {price} đồng. Cửa hàng giảm giá {pct}%. Hỏi khách hàng phải trả bao nhiêu tiền?"
        sol = (
            f"Lời giải:\n"
            f"Số tiền được giảm là:\n"
            f"{price} × {pct}% = {disc} (đồng)\n"
            f"Số tiền khách hàng phải trả sau khi giảm giá là:\n"
            f"{price} - {disc} = {final_p} (đồng)\n"
            f"Đáp số: {final_p}"
        )
        return q, sol, str(final_p)

    if kind == 4:
        ga = rng.randint(5, 35)
        cho = rng.randint(5, 35)
        tong_con = ga + cho
        tong_chan = 2 * ga + 4 * cho
        q = f"Vừa gà vừa chó có tất cả {tong_con} con, đếm được {tong_chan} cái chân. Hỏi có bao nhiêu con chó?"
        sol = (
            f"Lời giải:\n"
            f"Giả sử tất cả {tong_con} con đều là gà thì tổng số chân là:\n"
            f"{tong_con} × 2 = {2 * tong_con} (chân)\n"
            f"Số chân bị hụt đi so với thực tế là:\n"
            f"{tong_chan} - {2 * tong_con} = {tong_chan - 2 * tong_con} (chân)\n"
            f"Mỗi con chó hơn mỗi con gà 4 - 2 = 2 chân, nên số con chó là:\n"
            f"{tong_chan - 2 * tong_con} : 2 = {cho} (con)\n"
            f"Đáp số: {cho}"
        )
        return q, sol, str(cho)

    p1 = rng.randint(5, 30) * 1000
    k1 = rng.randint(2, 8)
    p2 = rng.randint(4, 25) * 1000
    k2 = rng.randint(2, 6)
    tot = p1 * k1 + p2 * k2
    q = f"{n1} mua {k1} quyển vở giá {p1} đồng/quyển và {k2} cây bút giá {p2} đồng/cây. Hỏi {n1} phải trả tất cả bao nhiêu tiền?"
    sol = (
        f"Lời giải:\n"
        f"- Tiền mua {k1} quyển vở: {k1} × {p1} = {k1 * p1} (đồng)\n"
        f"- Tiền mua {k2} cây bút: {k2} × {p2} = {k2 * p2} (đồng)\n"
        f"Tổng số tiền phải trả là:\n"
        f"{k1 * p1} + {k2 * p2} = {tot} (đồng)\n"
        f"Đáp số: {tot}"
    )
    return q, sol, str(tot)


def gen_geometry(rng: random.Random) -> Tuple[str, str, str]:
    shape = rng.randint(1, 3)
    if shape == 1:
        w = rng.randint(3, 50)
        h = w + rng.randint(2, 40)
        if rng.random() < 0.5:
            area = w * h
            q = f"Một hình chữ nhật có chiều dài {h} cm và chiều rộng {w} cm. Tính diện tích hình chữ nhật đó (theo cm²)."
            sol = f"Lời giải:\nDiện tích hình chữ nhật là:\nS = {h} × {w} = {area} (cm²)\nĐáp số: {area}"
            return q, sol, str(area)
        perim = 2 * (w + h)
        q = f"Một hình chữ nhật có chiều dài {h} m và chiều rộng {w} m. Tính chu vi hình chữ nhật đó (theo mét)."
        sol = f"Lời giải:\nChu vi hình chữ nhật là:\nP = ({h} + {w}) × 2 = {w + h} × 2 = {perim} (m)\nĐáp số: {perim}"
        return q, sol, str(perim)

    if shape == 2:
        base = rng.randint(4, 40) * 2
        height = rng.randint(3, 35)
        area = (base * height) // 2
        q = f"Tính diện tích tam giác có độ dài đáy {base} cm và chiều cao {height} cm."
        sol = (
            f"Lời giải:\n"
            f"Diện tích tam giác là:\n"
            f"S = ({base} × {height}) : 2 = {base * height} : 2 = {area} (cm²)\n"
            f"Đáp số: {area}"
        )
        return q, sol, str(area)

    triples = [(3, 4, 5), (5, 12, 13), (8, 15, 17), (7, 24, 25)]
    a0, b0, c0 = rng.choice(triples)
    k = rng.randint(1, 5)
    a, b, c = a0 * k, b0 * k, c0 * k
    q = f"Cho tam giác vuông có độ dài hai cạnh góc vuông là {a} cm và {b} cm. Tính độ dài cạnh huyền."
    sol = (
        f"Lời giải:\n"
        f"Áp dụng định lý Pythagore cho tam giác vuông:\n"
        f"Bình phương cạnh huyền = {a}² + {b}² = {a*a} + {b*b} = {c*c}\n"
        f"=> Độ dài cạnh huyền = √{c*c} = {c} (cm)\n"
        f"Đáp số: {c}"
    )
    return q, sol, str(c)


def gen_sequence_or_gcd(rng: random.Random) -> Tuple[str, str, str]:
    if rng.random() < 0.5:
        a = rng.randint(2, 20) * rng.randint(2, 8)
        b = rng.randint(2, 20) * rng.randint(2, 8)
        g = math.gcd(a, b)
        q = f"Tìm ước chung lớn nhất (ƯCLN) của {a} và {b}."
        sol = f"Lời giải:\nSử dụng thuật toán Euclid chia liên tiếp, ta tìm được ƯCLN({a}, {b}) = {g}.\nĐáp số: {g}"
        return q, sol, str(g)

    d = rng.randint(1, 5)
    start = rng.randint(1, 10)
    n = rng.randint(5, 30)
    end = start + (n - 1) * d
    total = (start + end) * n // 2
    q = f"Tính tổng dãy số cách đều: {start} + {start+d} + ... + {end} (biết dãy có {n} số hạng)."
    sol = (
        f"Lời giải:\n"
        f"Tổng dãy số cách đều là:\n"
        f"S = ({start} + {end}) × {n} : 2 = {start + end} × {n} : 2 = {total}\n"
        f"Đáp số: {total}"
    )
    return q, sol, str(total)


def generate_one_math_problem(rng: random.Random) -> Tuple[str, str, str]:
    gen_fn = rng.choices(
        [gen_pemdas, gen_fraction, gen_linear_equation, gen_word_problem, gen_geometry, gen_sequence_or_gcd],
        weights=[25, 15, 20, 22, 10, 8],
        k=1,
    )[0]
    return gen_fn(rng)


# ==============================================================================
# 2. CHUẨN HÓA DATASET TOÁN HỌC TỪ HUGGING FACE
# ==============================================================================

def extract_final_answer_from_text(text: str) -> Optional[str]:
    boxed = re.findall(r"\\boxed\{([^}]*)\}", text)
    if boxed:
        return boxed[-1].strip()
    m = re.search(r"(?:đáp án là|câu trả lời là|đáp số|kết quả là)[:\s]+([^\n.]+)", text, re.IGNORECASE)
    if m:
        return m.group(1).strip().rstrip(".")
    return None


def format_metamath_row(row: dict) -> Optional[Tuple[str, str]]:
    q = (row.get("query_vi") or "").strip()
    r = (row.get("response_vi") or "").strip()
    if not q or not r or len(q) < 10 or len(r) < 15:
        return None
    if "đáp số:" not in r.lower():
        ans = extract_final_answer_from_text(r)
        if ans:
            r = f"{r}\nĐáp số: {ans}"
    return q, r


# ==============================================================================
# 3. XÂY DỰNG DỮ LIỆU PRETRAIN (~500M TOKEN -> .BIN UINT16)
# ==============================================================================

def stream_pretrain_texts(synthetic_docs: int) -> Iterator[str]:
    rng = random.Random(42)

    # 1. Toán tổng hợp Python (lời giải chi tiết)
    for _ in range(synthetic_docs):
        q, sol, _ = generate_one_math_problem(rng)
        yield f"Bài toán: {q}\n{sol}"

    # 2. MetaMathQA tiếng Việt (395k bài toán giải từng bước)
    try:
        print("[DataGen] Đang stream 5CD-AI/Vietnamese-395k-meta-math-MetaMathQA-gg-translated...")
        mm_ds = load_dataset(
            "5CD-AI/Vietnamese-395k-meta-math-MetaMathQA-gg-translated",
            split="train",
            streaming=True,
        )
        for row in mm_ds:
            item = format_metamath_row(row)
            if item:
                yield f"Bài toán: {item[0]}\n{item[1]}"
    except Exception as e:
        print(f"[DataGen] Cảnh báo MetaMathQA: {e}")

    # 3. Wikipedia tiếng Việt
    try:
        print("[DataGen] Đang stream wikimedia/wikipedia (20231101.vi)...")
        wiki_ds = load_dataset("wikimedia/wikipedia", "20231101.vi", split="train", streaming=True)
        for row in wiki_ds:
            text = (row.get("text") or "").strip()
            if len(text) >= 120:
                yield text
    except Exception as e:
        print(f"[DataGen] Cảnh báo Wikipedia: {e}")

    # 4. FineWeb-2 tiếng Việt (dự phòng chắc chắn đủ 500M+ tokens)
    try:
        print("[DataGen] Đang stream HuggingFaceFW/fineweb-2 (vie_Latn)...")
        fw_ds = load_dataset("HuggingFaceFW/fineweb-2", name="vie_Latn", split="train", streaming=True)
        for row in fw_ds:
            text = (row.get("text") or "").strip()
            if len(text) >= 120:
                yield text
    except Exception as e:
        print(f"[DataGen] Cảnh báo FineWeb-2: {e}")


def build_pretrain_bin(cfg: DataConfig, target_tokens: int) -> None:
    os.makedirs(os.path.dirname(cfg.pretrain_train_bin), exist_ok=True)
    tok = MathTokenizer(cfg.tokenizer_path)

    val_target = min(cfg.val_pretrain_tokens, max(500_000, target_tokens // 50))
    train_target = target_tokens - val_target

    print(f"[Pretrain Data] Mục tiêu: Train={train_target:,} tokens | Val={val_target:,} tokens")
    batch_texts: List[str] = []
    batch_size = 512
    val_written = 0
    train_written = 0
    pbar = tqdm(total=target_tokens, unit="tok", desc="Tokenizing pretrain")

    with open(cfg.pretrain_val_bin, "wb") as f_val, open(cfg.pretrain_train_bin, "wb") as f_train:
        for text in stream_pretrain_texts(cfg.synthetic_pretrain_docs):
            batch_texts.append(text)
            if len(batch_texts) < batch_size:
                continue

            encoded = tok.encode_batch(batch_texts, add_eos=True)
            batch_texts.clear()
            arr = np.asarray([tid for seq in encoded for tid in seq], dtype=np.uint16)

            if val_written < val_target:
                take = arr[: val_target - val_written]
                take.tofile(f_val)
                val_written += len(take)
                pbar.update(len(take))
                arr = arr[len(take) :]

            if len(arr) > 0 and train_written < train_target:
                take = arr[: train_target - train_written]
                take.tofile(f_train)
                train_written += len(take)
                pbar.update(len(take))

            if train_written >= train_target and val_written >= val_target:
                break

        # Flush phần còn dư nếu stream kết thúc trước target
        if batch_texts and (train_written < train_target or val_written < val_target):
            encoded = tok.encode_batch(batch_texts, add_eos=True)
            arr = np.asarray([tid for seq in encoded for tid in seq], dtype=np.uint16)
            if val_written < val_target:
                take = arr[: val_target - val_written]
                take.tofile(f_val)
                val_written += len(take)
                pbar.update(len(take))
                arr = arr[len(take) :]
            if len(arr) > 0 and train_written < train_target:
                take = arr[: train_target - train_written]
                take.tofile(f_train)
                train_written += len(take)
                pbar.update(len(take))

    pbar.close()
    print(f"[Pretrain Data] Hoàn tất! Train={train_written:,} tokens, Val={val_written:,} tokens.")


# ==============================================================================
# 4. XÂY DỰNG DỮ LIỆU SFT GIẢI TOÁN + BỘ CHẤM ĐIỂM MATH_EVAL.JSONL
# ==============================================================================

def make_chat_sample(q: str, sol: str) -> List[Dict[str, str]]:
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": q},
        {"role": "assistant", "content": sol},
    ]


def build_sft_and_eval(cfg: DataConfig, max_seq_len: int = ModelConfig.max_seq_len) -> None:
    os.makedirs(os.path.dirname(cfg.sft_train_ids_bin), exist_ok=True)
    tok = MathTokenizer(cfg.tokenizer_path)

    sft_pairs: List[Tuple[str, str]] = []
    eval_items: List[Dict[str, str]] = []

    # 1. Sinh bài toán Python cho SFT + 200 bài riêng cho Eval
    rng_sft = random.Random(101)
    for _ in range(cfg.synthetic_sft_samples):
        q, sol, _ = generate_one_math_problem(rng_sft)
        sft_pairs.append((q, sol))
    print(f"[SFT] Đã sinh {cfg.synthetic_sft_samples:,} bài toán Python SFT.")

    rng_eval = random.Random(9999)
    for _ in range(cfg.eval_samples // 2):
        q, _, ans = generate_one_math_problem(rng_eval)
        eval_items.append({"question": q, "answer": ans, "source": "synthetic"})

    # 2. hllj/vi_gsm8k
    try:
        print("[SFT] Đang tải hllj/vi_gsm8k...")
        gsm = load_dataset("hllj/vi_gsm8k", split="train")
        gsm_list = list(gsm)
        split_idx = max(0, len(gsm_list) - (cfg.eval_samples // 2))
        for row in gsm_list[:split_idx]:
            q = (row.get("question") or "").strip()
            exp = (row.get("explanation") or "").strip()
            ans = str(row.get("answer") or "").strip()
            if q and exp and ans:
                sft_pairs.append((q, f"Lời giải:\n{exp}\nĐáp số: {ans}"))
        for row in gsm_list[split_idx:]:
            q = (row.get("question") or "").strip()
            ans = str(row.get("answer") or "").strip()
            if q and ans:
                eval_items.append({"question": q, "answer": ans, "source": "vi_gsm8k"})
        print(f"[SFT] -> Thêm {split_idx:,} mẫu train và {len(gsm_list) - split_idx} mẫu eval từ vi_gsm8k.")
    except Exception as e:
        print(f"[SFT] Cảnh báo vi_gsm8k: {e}")

    # 3. hllj/vi_grade_school_math_mcq (Toán tiểu học lớp 1-5 Việt Nam)
    try:
        print("[SFT] Đang tải hllj/vi_grade_school_math_mcq...")
        mcq = load_dataset("hllj/vi_grade_school_math_mcq", split="train")
        added = 0
        for row in mcq:
            q = (row.get("question") or "").strip()
            choices = row.get("choices")
            exp = (row.get("explanation") or "").strip()
            ans = str(row.get("answer") or "").strip()
            if not q or not exp:
                continue
            if isinstance(choices, list) and len(choices) > 0:
                q_full = f"{q}\nLựa chọn: " + " | ".join(str(c) for c in choices)
            else:
                q_full = q
            sol = exp if "đáp số" in exp.lower() else f"Lời giải:\n{exp}\nĐáp số: {ans}"
            sft_pairs.append((q_full, sol))
            added += 1
        print(f"[SFT] -> Thêm {added:,} mẫu từ vi_grade_school_math_mcq.")
    except Exception as e:
        print(f"[SFT] Cảnh báo vi_grade_school_math_mcq: {e}")

    # 4. 5CD-AI/Vietnamese-395k-meta-math-MetaMathQA-gg-translated
    try:
        print("[SFT] Đang tải 5CD-AI/Vietnamese-395k-meta-math-MetaMathQA-gg-translated...")
        mm = load_dataset("5CD-AI/Vietnamese-395k-meta-math-MetaMathQA-gg-translated", split="train")
        added = 0
        for row in mm:
            item = format_metamath_row(row)
            if item:
                sft_pairs.append(item)
                added += 1
        print(f"[SFT] -> Thêm {added:,} mẫu từ MetaMathQA-395k.")
    except Exception as e:
        print(f"[SFT] Cảnh báo MetaMathQA-395k: {e}")

    # Lưu tập đánh giá math_eval.jsonl
    with open(cfg.math_eval_jsonl, "w", encoding="utf-8") as f_eval:
        for item in eval_items:
            f_eval.write(json.dumps(item, ensure_ascii=False) + "\n")
    print(f"[Eval] Đã lưu {len(eval_items)} câu hỏi kiểm tra vào {cfg.math_eval_jsonl}")

    rng = random.Random(42)
    rng.shuffle(sft_pairs)

    ids_list: List[np.ndarray] = []
    labels_list: List[np.ndarray] = []
    skipped_long = 0

    for q, sol in tqdm(sft_pairs, desc="Tokenizing SFT Math"):
        conv = make_chat_sample(q, sol)
        in_ids, lbls = tok.encode_chat(conv, max_seq_len=max_seq_len + 1)
        # Bỏ qua bài dài hơn 512 tokens để không cắt mất 'Đáp số:'
        if len(in_ids) > max_seq_len:
            skipped_long += 1
            continue
        # Đảm bảo sau khi dịch trái 1 bước (lbls[1:]) vẫn còn token để tính loss
        if not any(x != -100 for x in lbls[1:]):
            continue
        pad_len = max_seq_len - len(in_ids)
        if pad_len > 0:
            in_ids = in_ids + [tok.pad_id] * pad_len
            lbls = lbls + [-100] * pad_len
        ids_list.append(np.asarray(in_ids, dtype=np.uint16))
        labels_list.append(np.asarray(lbls, dtype=np.int32))

    total = len(ids_list)
    val_count = max(500, min(4000, total // 25))
    train_count = total - val_count

    ids_arr = np.stack(ids_list, axis=0)
    lbls_arr = np.stack(labels_list, axis=0)

    ids_arr[:train_count].tofile(cfg.sft_train_ids_bin)
    lbls_arr[:train_count].tofile(cfg.sft_train_labels_bin)
    ids_arr[train_count:].tofile(cfg.sft_val_ids_bin)
    lbls_arr[train_count:].tofile(cfg.sft_val_labels_bin)

    print(
        f"[SFT] Hoàn tất! Giữ lại {total:,} mẫu chuẩn <= {max_seq_len} tokens "
        f"(bỏ qua {skipped_long:,} bài quá dài). Train={train_count:,}, Val={val_count:,}."
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["pretrain", "sft", "all"], required=True)
    parser.add_argument("--target_tokens", type=int, default=DataConfig.target_pretrain_tokens)
    args = parser.parse_args()

    dcfg = DataConfig()
    if args.mode in ("pretrain", "all"):
        build_pretrain_bin(dcfg, target_tokens=args.target_tokens)
    if args.mode in ("sft", "all"):
        build_sft_and_eval(dcfg, max_seq_len=ModelConfig.max_seq_len)
