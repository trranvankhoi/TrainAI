import argparse
import os
from typing import Dict, Iterator, List, Tuple

from datasets import load_dataset
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
from tqdm import tqdm

from config import DataConfig, ModelConfig, SpecialTokens


class MathTokenizer:
    def __init__(self, tokenizer_path: str = DataConfig.tokenizer_path):
        if not os.path.exists(tokenizer_path):
            raise FileNotFoundError(
                f"Không tìm thấy tokenizer tại '{tokenizer_path}'. "
                "Hãy chạy: python3 tokenizer.py --train"
            )
        self.tok = Tokenizer.from_file(tokenizer_path)
        self.special = SpecialTokens()
        self.pad_id = self.tok.token_to_id(self.special.pad_token)
        self.eos_id = self.tok.token_to_id(self.special.eos_token)
        self.im_start_id = self.tok.token_to_id(self.special.im_start_token)
        self.im_end_id = self.tok.token_to_id(self.special.im_end_token)

    @property
    def vocab_size(self) -> int:
        return self.tok.get_vocab_size()

    def encode(self, text: str, add_eos: bool = False) -> List[int]:
        ids = self.tok.encode(text).ids
        if add_eos:
            ids.append(self.eos_id)
        return ids

    def encode_batch(self, texts: List[str], add_eos: bool = True) -> List[List[int]]:
        encodings = self.tok.encode_batch(texts)
        if add_eos:
            return [enc.ids + [self.eos_id] for enc in encodings]
        return [enc.ids for enc in encodings]

    def decode(self, ids: List[int], skip_special_tokens: bool = True) -> str:
        return self.tok.decode(ids, skip_special_tokens=skip_special_tokens)

    def encode_chat(
        self, messages: List[Dict[str, str]], max_seq_len: int = ModelConfig.max_seq_len
    ) -> Tuple[List[int], List[int]]:
        """
        Mã hóa hội thoại ChatML:
        - System & User: labels = -100 (không tính loss)
        - Assistant: labels = token_ids của lời giải + <|im_end|>
        """
        input_ids: List[int] = []
        labels: List[int] = []

        for msg in messages:
            role = msg["role"].strip()
            content = msg["content"].strip()

            prefix_ids = self.tok.encode(f"{self.special.im_start_token}{role}\n").ids
            body_ids = self.tok.encode(f"{content}{self.special.im_end_token}").ids
            newline_ids = self.tok.encode("\n").ids

            input_ids.extend(prefix_ids)
            labels.extend([-100] * len(prefix_ids))

            input_ids.extend(body_ids)
            if role == "assistant":
                labels.extend(body_ids)
            else:
                labels.extend([-100] * len(body_ids))

            input_ids.extend(newline_ids)
            labels.extend([-100] * len(newline_ids))

        return input_ids[:max_seq_len], labels[:max_seq_len]

    def format_chat_prompt(self, messages: List[Dict[str, str]]) -> List[int]:
        prompt = ""
        for msg in messages:
            role = msg["role"].strip()
            content = msg["content"].strip()
            prompt += f"{self.special.im_start_token}{role}\n{content}{self.special.im_end_token}\n"
        prompt += f"{self.special.im_start_token}assistant\n"
        return self.tok.encode(prompt).ids


def stream_math_corpus_for_tokenizer(max_docs: int) -> Iterator[str]:
    count = 0
    print(f"[Tokenizer] Đang stream dữ liệu Toán & Tiếng Việt (tối đa {max_docs:,} văn bản)...")

    # 1. MetaMathQA tiếng Việt
    try:
        mm_ds = load_dataset(
            "5CD-AI/Vietnamese-395k-meta-math-MetaMathQA-gg-translated",
            split="train",
            streaming=True,
        )
        mm_limit = min(max_docs // 2, 100_000)
        for row in mm_ds:
            q = (row.get("query_vi") or "").strip()
            r = (row.get("response_vi") or "").strip()
            if q and r:
                yield f"Bài toán: {q}\nLời giải:\n{r}\nĐáp số: 0"
                count += 1
                if count >= mm_limit:
                    break
    except Exception as e:
        print(f"[Tokenizer] Cảnh báo MetaMathQA: {e}")

    # 2. Wikipedia tiếng Việt
    try:
        wiki_ds = load_dataset("wikimedia/wikipedia", "20231101.vi", split="train", streaming=True)
        for row in wiki_ds:
            text = (row.get("text") or "").strip()
            if len(text) >= 100:
                yield text
                count += 1
                if count >= max_docs:
                    break
    except Exception as e:
        print(f"[Tokenizer] Cảnh báo Wikipedia: {e}")

    # 3. Dự phòng FineWeb-2 nếu chưa đủ max_docs
    if count < max_docs:
        try:
            fw_ds = load_dataset("HuggingFaceFW/fineweb-2", name="vie_Latn", split="train", streaming=True)
            for row in fw_ds:
                text = (row.get("text") or "").strip()
                if len(text) >= 100:
                    yield text
                    count += 1
                    if count >= max_docs:
                        break
        except Exception as e:
            print(f"[Tokenizer] Cảnh báo FineWeb-2: {e}")


def train_tokenizer(
    out_path: str = DataConfig.tokenizer_path,
    vocab_size: int = ModelConfig.vocab_size,
    max_docs: int = DataConfig.tokenizer_train_docs,
) -> None:
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    special = SpecialTokens()

    tok = Tokenizer(models.BPE(unk_token=special.unk_token))
    # Tách riêng từng chữ số 0-9 giúp model tính toán chính xác hơn hẳn
    tok.pre_tokenizer = pre_tokenizers.Sequence([
        pre_tokenizers.Digits(individual_digits=True),
        pre_tokenizers.ByteLevel(add_prefix_space=False),
    ])
    tok.decoder = decoders.ByteLevel()

    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=2,
        special_tokens=special.to_list(),
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=True,
    )

    iterator = tqdm(stream_math_corpus_for_tokenizer(max_docs), total=max_docs, desc="Streaming")
    tok.train_from_iterator(iterator, trainer=trainer)
    tok.save(out_path)
    print(f"[Tokenizer] Đã lưu thành công tại '{out_path}' (vocab_size={tok.get_vocab_size()})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", action="store_true")
    parser.add_argument("--max_docs", type=int, default=DataConfig.tokenizer_train_docs)
    parser.add_argument("--out", type=str, default=DataConfig.tokenizer_path)
    args = parser.parse_args()

    if args.train:
        train_tokenizer(out_path=args.out, max_docs=args.max_docs)
    else:
        mt = MathTokenizer(args.out)
        sample = "Giải phương trình 2x + 1234 = 5678. Đáp số: 2222"
        enc = mt.tok.encode(sample)
        print("Vocab size:", mt.vocab_size)
        print("Tokens:", enc.tokens)
        print("Decoded:", mt.decode(enc.ids))
