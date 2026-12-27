"""
Vòng lặp Huấn luyện / Fine-tune (SFT) mô hình ngôn ngữ tiếng Việt từ đầu.
Giữ toàn bộ tối ưu hiệu năng cho 2x T4 GPU:
  - TokenBucketBatchSampler (gộp câu dài tương tự, giảm padding)
  - DynamicPadCollator (pad động theo batch, align 8 cho Tensor Core)
  - AMP float16 (torch.amp.autocast + GradScaler)
  - AdamW(fused=True) nếu CUDA hỗ trợ
  - align_gpus, persistent_workers, prefetch_factor

Thêm (theo yêu cầu SFT):
  - Loss Masking: chỉ tính CrossEntropyLoss trên phần trả lời của Trợ lý
    (phần prompt của người dùng gán ignore_index = -100).
  - Tùy chọn finetune_from (load trọng số từ model.pt cũ, reset optimizer,
    learning rate nhỏ hơn cho SFT).
  - Linear Warmup + Cosine Annealing LR scheduler.
  - Tách checkpoint định kỳ (_latest.pt) khỏi file model.pt (best_loss).
  - Lưu metadata cấu hình model vào checkpoint.
  - Hỗ trợ resume từ _latest.pt nếu Kaggle/Colab bị ngắt giữa chừng.
"""

import os
import random
import math
import json
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, Sampler
from tqdm import tqdm
from config import (
    DEVICE, LEARNING_RATE, SFT_LR, EPOCHS, GRADIENT_ACCUMULATION_STEPS,
    SAVE_EVERY, LOG_EVERY, MODEL_PATH, VOCAB_PATH, MERGES_PATH, MAX_LEN,
    NUM_GPUS, USER_TOKEN, ASSISTANT_TOKEN, EOS_TOKEN, FINETUNE_FROM,
    LATEST_MODEL_PATH, WARMUP_STEPS,
    EMBED_DIM, NUM_LAYERS, NUM_HEADS, FF_DIM,
)
from tokenizer import BPETokenizer
from model import create_model


IGNORE_INDEX = -100


class TextDataset(Dataset):
    """Mỗi sample là dict {"user": str, "assistant": str}.
    Encode thành input_ids (full chat) và labels (chỉ phần trả lời của Trợ lý).
    """

    def __init__(self, tokenizer, samples, max_len=MAX_LEN):
        self.tokenizer = tokenizer
        self.max_len = max_len
        self.examples = []  # list of dict {"input_ids": [...], "labels": [...]}
        self.lengths = []   # độ dài input_ids (dùng cho batching)

        bos_id = tokenizer.vocab.get("<bos>")
        eos_id = tokenizer.vocab.get("<eos>")
        pad_id = tokenizer.vocab.get("<pad>")

        for sample in tqdm(samples, desc="Đang mã hóa corpus"):
            user_text = sample["user"]
            assistant_text = sample["assistant"]

            # Tách encode prompt và assistant để tránh lỗi ranh giới BPE
            prompt_str = f"{USER_TOKEN} {user_text}\n{ASSISTANT_TOKEN}"
            assistant_str = f" {assistant_text}{EOS_TOKEN}"

            prompt_ids = tokenizer.encode(prompt_str)
            assistant_ids = tokenizer.encode(assistant_str)

            # Thêm <bos> vào đầu nếu có
            if bos_id is not None:
                full_ids = [bos_id] + prompt_ids + assistant_ids
                prompt_len = len([bos_id] + prompt_ids)
            else:
                full_ids = prompt_ids + assistant_ids
                prompt_len = len(prompt_ids)

            # Cắt nếu quá dài, nhưng đảm bảo còn ít nhất 1 token assistant để tính loss
            if len(full_ids) > max_len:
                if prompt_len >= max_len - 1:
                    # Prompt quá dài, bỏ mẫu này
                    continue
                full_ids = full_ids[:max_len]

            # Kiểm tra còn ít nhất 1 token assistant sau prompt để tính loss
            if len(full_ids) <= prompt_len:
                continue

            # Labels: phần prompt = IGNORE_INDEX, phần assistant + <eos> = ids thực
            labels = [IGNORE_INDEX] * prompt_len + full_ids[prompt_len:]

            # Cắt labels nếu cần (full_ids đã được cắt ở trên)
            if len(labels) > max_len:
                labels = labels[:max_len]

            self.examples.append({"input_ids": full_ids, "labels": labels})
            self.lengths.append(len(full_ids))

        sorted_lens = sorted(self.lengths)
        avg_len = sum(sorted_lens) / max(len(sorted_lens), 1)
        p95_len = sorted_lens[int(0.95 * (len(sorted_lens) - 1))] if sorted_lens else 0
        max_seen = sorted_lens[-1] if sorted_lens else 0
        print(f"Độ dài câu (token): trung bình={avg_len:.1f}, p95={p95_len}, max={max_seen}")

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, idx):
        return self.examples[idx]


class TokenBucketBatchSampler(Sampler):
    """Gộp câu dài tương tự để tổng token (đã pad bộ 8) ~ max_tokens."""

    def __init__(self, lengths, max_tokens=12288, max_batch_size=512, align_gpus=1):
        self.lengths = lengths
        self.max_tokens = max_tokens
        self.max_batch_size = max_batch_size
        self.align_gpus = max(1, align_gpus)
        self._cached_batches = None

    def _build_batches(self):
        indices = list(range(len(self.lengths)))
        indices.sort(key=lambda i: self.lengths[i] + random.uniform(-2, 2))

        batches = []
        cur_batch = []
        cur_max_len = 0

        for idx in indices:
            seq_len = max(2, ((self.lengths[idx] + 7) // 8) * 8)
            new_max_len = max(cur_max_len, seq_len)
            new_size = len(cur_batch) + 1

            if cur_batch and (
                new_size * new_max_len > self.max_tokens
                or new_size > self.max_batch_size
            ):
                trim = len(cur_batch) % self.align_gpus
                if trim and len(cur_batch) > self.align_gpus:
                    leftover = cur_batch[-trim:]
                    batches.append(cur_batch[:-trim])
                    cur_batch = leftover
                    cur_max_len = max(max(2, ((self.lengths[i] + 7) // 8) * 8) for i in cur_batch)
                else:
                    if len(cur_batch) >= self.align_gpus:
                        batches.append(cur_batch)
                    cur_batch = []
                    cur_max_len = 0

                new_max_len = max(cur_max_len, seq_len)
                new_size = len(cur_batch) + 1

            if cur_batch and (
                new_size * new_max_len > self.max_tokens
                or new_size > self.max_batch_size
            ):
                if len(cur_batch) >= self.align_gpus:
                    batches.append(cur_batch)
                cur_batch = []
                cur_max_len = 0
                new_max_len = seq_len

            cur_batch.append(idx)
            cur_max_len = new_max_len

        if len(cur_batch) >= self.align_gpus:
            trim = len(cur_batch) % self.align_gpus
            if trim:
                cur_batch = cur_batch[:-trim]
            if cur_batch:
                batches.append(cur_batch)

        random.shuffle(batches)
        return batches

    def __iter__(self):
        batches = self._cached_batches if self._cached_batches is not None else self._build_batches()
        self._cached_batches = None
        yield from batches

    def __len__(self):
        self._cached_batches = self._build_batches()
        return len(self._cached_batches)


class DynamicPadCollator:
    def __init__(self, pad_id, ignore_index=IGNORE_INDEX, max_len=MAX_LEN):
        self.pad_id = pad_id
        self.ignore_index = ignore_index
        self.max_len = max_len

    def __call__(self, batch):
        seq_len = max(len(x["input_ids"]) for x in batch)
        seq_len = max(2, ((seq_len + 7) // 8) * 8)
        seq_len = min(seq_len, self.max_len)

        input_ids = []
        labels = []
        for x in batch:
            ids = x["input_ids"][:seq_len]
            lbl = x["labels"][:seq_len]
            pad_len = seq_len - len(ids)
            input_ids.append(ids + [self.pad_id] * pad_len)
            labels.append(lbl + [self.ignore_index] * pad_len)

        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }


def load_corpus_jsonl(path):
    """Đọc file JSONL thành danh sách sample."""
    texts = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                import json
                texts.append(json.loads(line))
    return texts


def _get_model_state_dict(model):
    if hasattr(model, "module"):
        return model.module.state_dict()
    return model.state_dict()


def get_lr_scheduler(optimizer, warmup_steps, max_steps, base_lr):
    """Linear Warmup + Cosine Annealing. Trả về hàm lấy lr theo step."""
    def lr_lambda(step):
        # step bắt đầu từ 1 sau optimizer.step()
        if step < warmup_steps:
            return float(step + 1) / float(max(1, warmup_steps))
        progress = float(step - warmup_steps) / float(max(1, max_steps - warmup_steps))
        progress = min(1.0, progress)
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def train_model(
    corpus_path,
    epochs=EPOCHS,
    lr=SFT_LR,
    save_path=MODEL_PATH,
    latest_save_path=LATEST_MODEL_PATH,
    warmup_steps=WARMUP_STEPS,
    finetune_from=FINETUNE_FROM,
    resume_from=None,
):
    print(f"Sử dụng thiết bị: {DEVICE}")

    # 1. Tải corpus
    print("Đang tải corpus...")
    samples = load_corpus_jsonl(corpus_path)
    print(f"Có {len(samples)} mẫu hội thoại trong corpus.")

    # 2. Tokenizer
    if os.path.exists(VOCAB_PATH) and os.path.exists(MERGES_PATH):
        tokenizer = BPETokenizer.load(VOCAB_PATH, MERGES_PATH)
    else:
        print("Chưa tìm thấy vocab/merges. Đang train tokenizer từ corpus...")
        tokenizer = BPETokenizer()
        all_texts = [s["user"] for s in samples] + [s["assistant"] for s in samples]
        tokenizer.train(all_texts)
        tokenizer.save(VOCAB_PATH, MERGES_PATH)
        print(f"Đã lưu vocab vào {VOCAB_PATH} và merges vào {MERGES_PATH}")

    # 3. Dataset
    dataset = TextDataset(tokenizer, samples, max_len=MAX_LEN)
    num_gpus = torch.cuda.device_count() if DEVICE.type == "cuda" else 1
    batch_sampler = TokenBucketBatchSampler(
        dataset.lengths,
        max_tokens=12288,
        max_batch_size=512,
        align_gpus=num_gpus,
    )
    collator = DynamicPadCollator(tokenizer.vocab.get("<pad>", 0), IGNORE_INDEX, MAX_LEN)

    num_workers = min(4, os.cpu_count() or 2)
    loader_kwargs = {
        "batch_sampler": batch_sampler,
        "collate_fn": collator,
        "num_workers": num_workers,
        "pin_memory": (DEVICE.type == "cuda"),
    }
    if num_workers > 0:
        loader_kwargs["persistent_workers"] = True
        loader_kwargs["prefetch_factor"] = 2
    dataloader = DataLoader(dataset, **loader_kwargs)

    # 4. Model
    model = create_model(vocab_size=len(tokenizer))

    # Helper: chuẩn hóa state_dict (bỏ tiền tố "module." nếu lưu từ DataParallel)
    def _strip_module_prefix(sd):
        return {k[7:] if k.startswith("module.") else k: v for k, v in sd.items()}

    # 5 & 6. Nạp trọng số / Resume (ưu tiên resume_from cao hơn finetune_from)
    start_epoch = 0
    global_step = 0
    best_loss = float("inf")

    if resume_from and os.path.exists(resume_from):
        print(f"Resume từ checkpoint: {resume_from}")
        checkpoint = torch.load(resume_from, map_location=DEVICE, weights_only=False)
        target_model = model.module if hasattr(model, "module") else model
        target_model.load_state_dict(_strip_module_prefix(checkpoint["model_state_dict"]), strict=False)
        global_step = checkpoint.get("step", 0)
        start_epoch = checkpoint.get("epoch", 0)
        best_loss = checkpoint.get("best_loss", checkpoint.get("loss", float("inf")))
        print(f"Resume từ {resume_from} | step={global_step}, epoch={start_epoch}, best_loss={best_loss:.4f}")
    elif finetune_from and os.path.exists(finetune_from):
        print(f"Fine-tune từ checkpoint: {finetune_from}")
        ckpt = torch.load(finetune_from, map_location=DEVICE, weights_only=False)
        if isinstance(ckpt, dict) and "model_state_dict" in ckpt:
            state_dict = ckpt["model_state_dict"]
        else:
            state_dict = ckpt
        state_dict = _strip_module_prefix(state_dict)
        # Unwrap DataParallel trước khi load để tránh mất hoàn toàn trọng số
        target_model = model.module if hasattr(model, "module") else model
        missing, unexpected = target_model.load_state_dict(state_dict, strict=False)
        print(f"Đã nạp trọng số | missing={len(missing)}, unexpected={len(unexpected)}")

    # 7. Optimizer & Scheduler (tạo sau khi load state để có đúng param groups)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, fused=(DEVICE.type == "cuda"))

    steps_per_epoch = math.ceil(len(dataloader) / GRADIENT_ACCUMULATION_STEPS)
    max_steps = epochs * steps_per_epoch
    scheduler = get_lr_scheduler(optimizer, warmup_steps, max_steps, lr)

    # Nếu resume, áp dụng lại state đã lưu ở trên
    if resume_from and os.path.exists(resume_from):
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        scheduler.load_state_dict(checkpoint["scheduler_state_dict"])

    criterion = nn.CrossEntropyLoss(ignore_index=IGNORE_INDEX)
    use_amp = (DEVICE.type == "cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    model.train()
    optimizer.zero_grad(set_to_none=True)

    print(
        f"Bắt đầu train SFT... (max_tokens=12288, grad_accum={GRADIENT_ACCUMULATION_STEPS}, "
        f"fp16={use_amp}, workers={num_workers}, max_steps={max_steps})"
    )

    for epoch in range(start_epoch, epochs):
        running_loss = 0.0
        total_loss_val = 0.0
        batches_since_log = 0
        num_batches = 0
        last_logged_loss = 0.0

        pbar = tqdm(dataloader, desc=f"Epoch {epoch + 1}/{epochs}")
        total_iter_batches = len(pbar)

        for batch_idx, batch in enumerate(pbar):
            input_ids = batch["input_ids"].to(DEVICE, non_blocking=True)
            labels = batch["labels"].to(DEVICE, non_blocking=True)

            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                logits = model(input_ids)
                # Shift: logits[:, t] dự đoán token t+1
                shift_logits = logits[:, :-1, :].contiguous()
                shift_labels = labels[:, 1:].contiguous()
                loss = criterion(
                    shift_logits.reshape(-1, shift_logits.size(-1)),
                    shift_labels.reshape(-1),
                )
                loss = loss / GRADIENT_ACCUMULATION_STEPS

            scaler.scale(loss).backward()

            step_loss = loss.detach().item() * GRADIENT_ACCUMULATION_STEPS
            running_loss += step_loss
            total_loss_val += step_loss
            batches_since_log += 1
            num_batches += 1

            is_update_step = (
                (batch_idx + 1) % GRADIENT_ACCUMULATION_STEPS == 0
                or (batch_idx + 1) == total_iter_batches
            )
            if is_update_step:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scale_before = scaler.get_scale()
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)

                # Chỉ step scheduler nếu optimizer thực sự cập nhật (bỏ qua khi overflow)
                if scaler.get_scale() >= scale_before:
                    scheduler.step()
                global_step += 1

                if global_step % LOG_EVERY == 0:
                    avg_period = running_loss / max(batches_since_log, 1)
                    last_logged_loss = avg_period
                    pbar.set_postfix({
                        "loss": f"{avg_period:.4f}",
                        "step": global_step,
                        "lr": f"{scheduler.get_last_lr()[0]:.2e}",
                        "bs": input_ids.size(0),
                        "len": input_ids.size(1),
                    })
                    running_loss = 0.0
                    batches_since_log = 0

                if global_step % SAVE_EVERY == 0:
                    # Lưu loss hiện tại (không reset bởi LOG_EVERY vì đã xử lý riêng)
                    ckpt_loss = running_loss / max(batches_since_log, 1) if batches_since_log > 0 else last_logged_loss
                    torch.save({
                        "model_state_dict": _get_model_state_dict(model),
                        "optimizer_state_dict": optimizer.state_dict(),
                        "scheduler_state_dict": scheduler.state_dict(),
                        "step": global_step,
                        "epoch": epoch,
                        "loss": ckpt_loss,
                        "best_loss": best_loss,
                        "config": {
                            "vocab_size": len(tokenizer),
                            "embed_dim": EMBED_DIM,
                            "num_layers": NUM_LAYERS,
                            "num_heads": NUM_HEADS,
                            "ff_dim": FF_DIM,
                            "max_len": MAX_LEN,
                            "chat_format": f"{USER_TOKEN} {{user}}\n{ASSISTANT_TOKEN} {{assistant}}{EOS_TOKEN}",
                        },
                    }, latest_save_path)
                    print(f"\n[Checkpoint] Đã lưu model_latest tại step {global_step}")

        avg_epoch_loss = total_loss_val / max(num_batches, 1) if num_batches else 0.0
        print(f"Epoch {epoch + 1} hoàn tất. Loss trung bình: {avg_epoch_loss:.4f}")

        if avg_epoch_loss < best_loss:
            best_loss = avg_epoch_loss
            torch.save({
                "model_state_dict": _get_model_state_dict(model),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "epoch": epoch,
                "step": global_step,
                "loss": best_loss,
                "config": {
                    "vocab_size": len(tokenizer),
                    "embed_dim": EMBED_DIM,
                    "num_layers": NUM_LAYERS,
                    "num_heads": NUM_HEADS,
                    "ff_dim": FF_DIM,
                    "max_len": MAX_LEN,
                    "chat_format": f"{USER_TOKEN} {{user}}\n{ASSISTANT_TOKEN} {{assistant}}{EOS_TOKEN}",
                },
            }, save_path)
            print(f"[Best] Đã lưu model tốt nhất tại epoch {epoch + 1} (loss={best_loss:.4f})")

    # Lưu checkpoint cuối cùng vào latest (không ghi đè model.pt nếu không phải best)
    torch.save({
        "model_state_dict": _get_model_state_dict(model),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "tokenizer_vocab": tokenizer.vocab,
        "tokenizer_merges": tokenizer.merges,
        "epoch": epochs,
        "step": global_step,
        "loss": avg_epoch_loss,
        "best_loss": best_loss,
        "config": {
            "vocab_size": len(tokenizer),
            "embed_dim": EMBED_DIM,
            "num_layers": NUM_LAYERS,
            "num_heads": NUM_HEADS,
            "ff_dim": FF_DIM,
            "max_len": MAX_LEN,
            "chat_format": f"{USER_TOKEN} {{user}}\n{ASSISTANT_TOKEN} {{assistant}}{EOS_TOKEN}",
        },
    }, latest_save_path)
    print(f"Hoàn thành train SFT. Model tốt nhất: {save_path} (loss={best_loss:.4f})")
    print(f"Checkpoint cuối: {latest_save_path}")
    return model, tokenizer


if __name__ == "__main__":
    from config import CORPUS_PATH
    train_model(CORPUS_PATH)
