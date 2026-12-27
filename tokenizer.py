"""
BPE Tokenizer viết từ đầu (không dùng thư viện transformers).
Hỗ trợ:
- Huấn luyện BPE trên corpus tiếng Việt
- Mã hóa văn bản -> danh sách ID
- Giải mã ID -> văn bản tự nhiên (không chèn khoảng trắng vào giữa subword, không mất dấu câu)
- Lưu/tải vocab và merges
- Xử lý đúng special tokens
"""

import json
import re
from collections import Counter
from typing import List, Dict, Tuple, Optional
from config import SPECIAL_TOKENS, VOCAB_SIZE, MIN_FREQ, VOCAB_PATH, MERGES_PATH


def get_base_vocab(text: str) -> List[str]:
    """Lấy tất cả ký tự đơn trong văn bản làm vocab cơ bản."""
    chars = set()
    for ch in text:
        chars.add(ch)
    return sorted(list(chars))


def get_word_freqs(texts: List[str]) -> Dict[str, int]:
    """Đếm tần suất từng từ (tách theo khoảng trắng)."""
    freqs = Counter()
    for text in texts:
        for word in text.split():
            freqs[word] += 1
    return dict(freqs)


def get_pair_freqs(word_freqs: Dict[str, int], splits: Dict[str, List[str]]) -> Counter:
    """Đếm tần suất cặp từ 조각 liền kề."""
    pair_freqs = Counter()
    for word, freq in word_freqs.items():
        split = splits[word]
        for i in range(len(split) - 1):
            pair_freqs[(split[i], split[i + 1])] += freq
    return pair_freqs


def merge_pair(splits: Dict[str, List[str]], pair: Tuple[str, str], word_freqs: Dict[str, int]):
    """Gộp cặp từ 조각 phổ biến nhất trong tất cả các từ."""
    first, second = pair
    new_token = first + second
    for word in word_freqs:
        split = splits[word]
        i = 0
        while i < len(split) - 1:
            if split[i] == first and split[i + 1] == second:
                split = split[:i] + [new_token] + split[i + 2:]
            else:
                i += 1
        splits[word] = split


class BPETokenizer:
    def __init__(self, vocab_size: int = VOCAB_SIZE, min_freq: int = MIN_FREQ,
                 special_tokens: Optional[List[str]] = None):
        self.vocab_size = vocab_size
        self.min_freq = min_freq
        raw_special = SPECIAL_TOKENS if special_tokens is None else special_tokens
        self.special_tokens = list(raw_special.values()) if isinstance(raw_special, dict) else list(raw_special)
        self.vocab: Dict[str, int] = {}
        self.inv_vocab: Dict[int, str] = {}
        self.merges: List[Tuple[str, str]] = []
        self.merge_ranks: Dict[Tuple[str, str], int] = {}
        self.word_cache: Dict[str, List[int]] = {}
        self.unk_id: Optional[int] = None
        self.trained = False

    def _init_helpers(self):
        self.inv_vocab = {v: k for k, v in self.vocab.items()}
        self.merge_ranks = {}
        for i, pair in enumerate(self.merges):
            if pair not in self.merge_ranks:
                self.merge_ranks[pair] = i
        self.word_cache = {}
        if " unknown" in self.vocab:
            self.unk_id = self.vocab[" unknown"]
        else:
            # Fallback: dùng token đầu tiên nếu không tìm thấy ' unknown'
            self.unk_id = next(iter(self.vocab.values())) if self.vocab else None

    def train(self, texts: List[str]):
        """Huấn luyện BPE trên danh sách câu văn."""
        print("Đang huấn luyện BPE tokenizer...")
        self.vocab = {}
        self.merges = []
        for token in self.special_tokens:
            if token not in self.vocab:
                self.vocab[token] = len(self.vocab)

        for ch in get_base_vocab(" ".join(texts)):
            if ch not in self.vocab:
                self.vocab[ch] = len(self.vocab)

        word_freqs = get_word_freqs(texts)
        splits = {word: list(word) for word in word_freqs}

        current_size = len(self.vocab)
        while current_size < self.vocab_size:
            pair_freqs = get_pair_freqs(word_freqs, splits)
            if not pair_freqs:
                break
            best_pair = pair_freqs.most_common(1)[0][0]
            if pair_freqs[best_pair] < self.min_freq:
                break
            merge_pair(splits, best_pair, word_freqs)
            self.merges.append(best_pair)
            new_token = best_pair[0] + best_pair[1]
            if new_token not in self.vocab:
                self.vocab[new_token] = len(self.vocab)
                current_size += 1

        self._init_helpers()
        self.trained = True
        print(f"Tokenizer đã train xong. Vocab size: {len(self.vocab)}, Merges: {len(self.merges)}")

    def _encode_word(self, word: str) -> List[int]:
        """Mã hóa một từ (không có khoảng trắng) thành danh sách ID."""
        cached = self.word_cache.get(word)
        if cached is not None:
            return cached

        split = list(word)
        while len(split) > 1:
            best_rank = float("inf")
            best_pair = None
            for i in range(len(split) - 1):
                pair = (split[i], split[i + 1])
                rank = self.merge_ranks.get(pair)
                if rank is not None and rank < best_rank:
                    best_rank = rank
                    best_pair = pair

            if best_pair is None:
                break

            first, second = best_pair
            merged = first + second
            new_split = []
            i = 0
            while i < len(split):
                if i < len(split) - 1 and split[i] == first and split[i + 1] == second:
                    new_split.append(merged)
                    i += 2
                else:
                    new_split.append(split[i])
                    i += 1
            split = new_split

        ids = [self.vocab.get(token, self.unk_id) for token in split]
        self.word_cache[word] = ids
        return ids

    def encode(self, text: str) -> List[int]:
        """Mã hóa văn bản thành danh sách ID.
        Tách theo khoảng trắng, mỗi từ được mã hóa riêng (giữ nguyên ranh giới từ).
        """
        if not self.trained:
            raise ValueError("Tokenizer chưa được train. Hãy gọi train() trước.")
        tokens = []
        for word in text.split():
            # Special token không được tách thành các subword (giữ nguyên làm 1 token)
            if word in self.special_tokens:
                tokens.append(self.vocab[word])
                continue
            tokens.extend(self._encode_word(word))
        return tokens

    def decode(self, ids: List[int]) -> str:
        """Giải mã danh sách ID thành văn bản tiếng Việt tự nhiên.
        - Bỏ qua special tokens.
        - Nối các token bằng khoảng trắng (BPE đã gộp các thành phần của cùng một từ).
        - Chuẩn hóa khoảng trắng và dấu câu.
        """
        tokens = []
        for id_ in ids:
            token = self.inv_vocab.get(id_)
            if token is None:
                continue
            if token in self.special_tokens or token in ("<bos>", "<eos>", "<pad>", " unknown"):
                continue
            tokens.append(token)

        text = " ".join(tokens)
        # Xóa khoảng trắng trước dấu câu
        text = re.sub(r'\s+([.,!?;:])', r'\1', text)
        # Xóa khoảng trắng dư
        text = re.sub(r'\s+', ' ', text).strip()
        return text

    def save(self, vocab_path: str = VOCAB_PATH, merges_path: str = MERGES_PATH):
        """Lưu vocab và merges ra file."""
        with open(vocab_path, "w", encoding="utf-8") as f:
            json.dump(self.vocab, f, ensure_ascii=False, indent=2)
        merges_list = [[a, b] for a, b in self.merges]
        with open(merges_path, "w", encoding="utf-8") as f:
            json.dump(merges_list, f, ensure_ascii=False, indent=2)
        print(f"Đã lưu vocab vào {vocab_path}")
        print(f"Đã lưu merges vào {merges_path}")

    @classmethod
    def load(cls, vocab_path: str = VOCAB_PATH, merges_path: str = MERGES_PATH):
        """Tải vocab và merges từ file."""
        with open(vocab_path, "r", encoding="utf-8") as f:
            vocab = json.load(f)
        with open(merges_path, "r", encoding="utf-8") as f:
            merges_list = json.load(f)

        tokenizer = cls()
        tokenizer.vocab = vocab
        tokenizer.merges = [tuple(m) for m in merges_list]
        tokenizer._init_helpers()
        tokenizer.trained = True
        print(f"Đã tải tokenizer từ {vocab_path} (Vocab size: {len(vocab)}, Merges: {len(merges_list)})")
        return tokenizer

    def __len__(self):
        return len(self.vocab)
