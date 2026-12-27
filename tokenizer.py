import json
import re
from collections import Counter
from typing import List, Dict, Tuple, Optional
from config import SPECIAL_TOKENS, VOCAB_SIZE, MIN_FREQ, VOCAB_PATH, MERGES_PATH


def get_base_vocab(text: str) -> List[str]:
    return sorted(set(text))


def get_word_freqs(texts: List[str]) -> Dict[str, int]:
    freqs = Counter()
    for text in texts:
        for word in text.split():
            freqs[word] += 1
    return dict(freqs)


def get_pair_freqs(word_freqs: Dict[str, int], splits: Dict[str, List[str]]) -> Counter:
    pair_freqs = Counter()
    for word, freq in word_freqs.items():
        split = splits[word]
        for i in range(len(split) - 1):
            pair_freqs[(split[i], split[i + 1])] += freq
    return pair_freqs


def merge_pair(splits: Dict[str, List[str]], pair: Tuple[str, str], word_freqs: Dict[str, int]):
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
        if "<unk>" in self.vocab:
            self.unk_id = self.vocab["<unk>"]
        else:
            raise KeyError(f"Khong tim thay '<unk>' trong vocab! 6 key dau: {list(self.vocab.keys())[:6]}")

    def train(self, texts: List[str]):
        print("Dang huan luyen BPE tokenizer...")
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
        print(f"Tokenizer da train xong. Vocab size: {len(self.vocab)}, Merges: {len(self.merges)}")

    def _encode_word(self, word: str) -> List[int]:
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
        if not self.trained:
            raise ValueError("Tokenizer chua duoc train. Hay goi train() truoc.")
        tokens = []
        for word in text.split():
            tokens.extend(self._encode_word(word))
        return tokens

    def decode(self, ids: List[int]) -> str:
        skip_tokens = set(self.special_tokens) | {"<bos>", "<eos>", "<pad>", "<unk>"}
        tokens = [
            token for id_ in ids
            if (token := self.inv_vocab.get(id_)) is not None and token not in skip_tokens
        ]
        text = " ".join(tokens)
        text = re.sub(r'\s+([.,!?;:])', r'\1', text)
        text = re.sub(r'\s+', ' ', text).strip()
        return text

    def save(self, vocab_path: str = VOCAB_PATH, merges_path: str = MERGES_PATH):
        with open(vocab_path, "w", encoding="utf-8") as f:
            json.dump(self.vocab, f, ensure_ascii=False, indent=2)
        with open(merges_path, "w", encoding="utf-8") as f:
            json.dump([[a, b] for a, b in self.merges], f, ensure_ascii=False, indent=2)
        print(f"Da luu vocab vao {vocab_path}")
        print(f"Da luu merges vao {merges_path}")

    @classmethod
    def load(cls, vocab_path: str = VOCAB_PATH, merges_path: str = MERGES_PATH):
        with open(vocab_path, "r", encoding="utf-8") as f:
            vocab = json.load(f)
        with open(merges_path, "r", encoding="utf-8") as f:
            merges_list = json.load(f)

        tokenizer = cls()
        tokenizer.vocab = vocab
        tokenizer.merges = [tuple(m) for m in merges_list]
        tokenizer._init_helpers()
        tokenizer.trained = True
        print(f"Da tai tokenizer tu {vocab_path} (Vocab size: {len(vocab)}, Merges: {len(merges_list)})")
        return tokenizer

    def __len__(self):
        return len(self.vocab)
