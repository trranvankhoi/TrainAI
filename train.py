import argparse
import math
import os
import time
from contextlib import nullcontext

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Dataset, DistributedSampler

from config import DataConfig, ModelConfig, PretrainTrainConfig, SFTTrainConfig
from model import VietMiniLLM


class PretrainMemmapDataset(Dataset):
    def __init__(self, bin_path: str, seq_len: int):
        if not os.path.exists(bin_path):
            raise FileNotFoundError(f"Không tìm thấy {bin_path}. Hãy chạy data_gen.py --mode pretrain trước.")
        self.data = np.memmap(bin_path, dtype=np.uint16, mode="r")
        self.seq_len = seq_len
        self.n_chunks = (len(self.data) - 1) // seq_len

    def __len__(self) -> int:
        return self.n_chunks

    def __getitem__(self, idx: int):
        start = idx * self.seq_len
        chunk = self.data[start : start + self.seq_len + 1].astype(np.int64)
        x = torch.from_numpy(chunk[:-1].copy())
        y = torch.from_numpy(chunk[1:].copy())
        return x, y


class SFTMemmapDataset(Dataset):
    def __init__(self, ids_path: str, labels_path: str, seq_len: int):
        if not (os.path.exists(ids_path) and os.path.exists(labels_path)):
            raise FileNotFoundError(f"Không tìm thấy dữ liệu SFT. Hãy chạy data_gen.py --mode sft trước.")
        self.ids = np.memmap(ids_path, dtype=np.uint16, mode="r").reshape(-1, seq_len)
        self.labels = np.memmap(labels_path, dtype=np.int32, mode="r").reshape(-1, seq_len)

    def __len__(self) -> int:
        return self.ids.shape[0]

    def __getitem__(self, idx: int):
        full_ids = self.ids[idx].astype(np.int64)
        full_lbls = self.labels[idx].astype(np.int64)
        # Dịch trái 1 bước cho causal next-token prediction
        x = torch.from_numpy(full_ids[:-1].copy())
        y = torch.from_numpy(full_lbls[1:].copy())
        return x, y


def setup_ddp():
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        rank = int(os.environ["RANK"])
        local_rank = int(os.environ["LOCAL_RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        dist.init_process_group(backend="nccl")
        torch.cuda.set_device(local_rank)
        device = torch.device("cuda", local_rank)
        return True, rank, local_rank, world_size, device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return False, 0, 0, 1, device


def cleanup_ddp(is_ddp: bool):
    if is_ddp:
        dist.destroy_process_group()


def get_cosine_lr(step: int, warmup_steps: int, max_steps: int, max_lr: float, min_lr: float) -> float:
    if step < warmup_steps:
        return max_lr * (step + 1) / max(1, warmup_steps)
    if step >= max_steps:
        return min_lr
    decay_ratio = (step - warmup_steps) / max(1, max_steps - warmup_steps)
    coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))
    return min_lr + coeff * (max_lr - min_lr)


def configure_optimizer(model: VietMiniLLM, lr: float, weight_decay: float):
    # Chỉ áp dụng weight decay cho ma trận >= 2D, không áp dụng cho RMSNorm 1D
    decay_params = []
    nodecay_params = []
    seen = set()
    for p in model.parameters():
        if not p.requires_grad or id(p) in seen:
            continue
        seen.add(id(p))
        if p.dim() >= 2:
            decay_params.append(p)
        else:
            nodecay_params.append(p)

    optim_groups = [
        {"params": decay_params, "weight_decay": weight_decay},
        {"params": nodecay_params, "weight_decay": 0.0},
    ]
    use_fused = torch.cuda.is_available()
    return torch.optim.AdamW(optim_groups, lr=lr, betas=(0.9, 0.95), eps=1e-8, fused=use_fused)


@torch.no_grad()
def evaluate(model, val_loader, eval_batches: int, device, ctx, is_ddp: bool) -> float:
    model.eval()
    total_loss = 0.0
    n = 0
    for i, (x, y) in enumerate(val_loader):
        if i >= eval_batches:
            break
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        with ctx:
            _, loss, _ = model(x, targets=y)
        total_loss += loss.item()
        n += 1

    avg = total_loss / max(1, n)
    if is_ddp:
        t = torch.tensor([avg], device=device)
        dist.all_reduce(t, op=dist.ReduceOp.AVG)
        avg = t.item()
    model.train()
    return avg


def save_checkpoint(
    path: str,
    raw_model: VietMiniLLM,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    step: int,
    best_val_loss: float,
    model_cfg: ModelConfig,
):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp_path = path + ".tmp"
    torch.save(
        {
            "model": raw_model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scaler": scaler.state_dict(),
            "step": step,
            "best_val_loss": best_val_loss,
            "model_config": vars(model_cfg),
        },
        tmp_path,
    )
    os.replace(tmp_path, path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["pretrain", "sft"], required=True)
    parser.add_argument("--resume", action="store_true", help="Tiếp tục từ checkpoints/<stage>/latest.pt")
    parser.add_argument("--init_from", type=str, default="", help="Đường dẫn checkpoint pretrain để chạy SFT")
    args = parser.parse_args()

    is_ddp, rank, local_rank, world_size, device = setup_ddp()
    is_master = rank == 0
    dcfg = DataConfig()
    mcfg = ModelConfig()

    if args.stage == "pretrain":
        tcfg = PretrainTrainConfig()
        train_ds = PretrainMemmapDataset(dcfg.pretrain_train_bin, mcfg.max_seq_len)
        val_ds = PretrainMemmapDataset(dcfg.pretrain_val_bin, mcfg.max_seq_len)
        max_steps = tcfg.max_steps
        warmup_steps = tcfg.warmup_steps
    else:
        tcfg = SFTTrainConfig()
        mcfg.dropout = tcfg.dropout
        train_ds = SFTMemmapDataset(dcfg.sft_train_ids_bin, dcfg.sft_train_labels_bin, mcfg.max_seq_len)
        val_ds = SFTMemmapDataset(dcfg.sft_val_ids_bin, dcfg.sft_val_labels_bin, mcfg.max_seq_len)
        steps_per_epoch = max(1, len(train_ds) // (tcfg.micro_batch_size * world_size * tcfg.grad_accum_steps))
        max_steps = steps_per_epoch * tcfg.epochs
        warmup_steps = int(max_steps * tcfg.warmup_ratio)

    torch.manual_seed(tcfg.seed + rank)
    np.random.seed(tcfg.seed + rank)

    train_sampler = DistributedSampler(train_ds, num_replicas=world_size, rank=rank, shuffle=True) if is_ddp else None
    val_sampler = DistributedSampler(val_ds, num_replicas=world_size, rank=rank, shuffle=False) if is_ddp else None

    train_loader = DataLoader(
        train_ds,
        batch_size=tcfg.micro_batch_size,
        shuffle=(train_sampler is None),
        sampler=train_sampler,
        num_workers=2,
        pin_memory=True,
        drop_last=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=tcfg.micro_batch_size,
        shuffle=False,
        sampler=val_sampler,
        num_workers=2,
        pin_memory=True,
        drop_last=False,
    )

    raw_model = VietMiniLLM(mcfg).to(device)
    if is_master:
        print(f"[{args.stage.upper()}] Số tham số mô hình: {raw_model.count_parameters():,} "
              f"({raw_model.count_parameters()/1e6:.2f}M) | GPUs: {world_size} | Max steps: {max_steps:,}")

    optimizer = configure_optimizer(raw_model, lr=tcfg.max_lr, weight_decay=tcfg.weight_decay)
    use_amp = device.type == "cuda"
    # T4 không có BF16 hardware -> dùng FP16 + GradScaler
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    ctx = torch.amp.autocast("cuda", dtype=torch.float16) if use_amp else nullcontext()

    start_step = 0
    best_val_loss = float("inf")
    latest_ckpt = os.path.join(tcfg.out_dir, "latest.pt")

    if args.resume and os.path.exists(latest_ckpt):
        ckpt = torch.load(latest_ckpt, map_location=device, weights_only=False)
        raw_model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        scaler.load_state_dict(ckpt["scaler"])
        start_step = ckpt["step"]
        best_val_loss = ckpt["best_val_loss"]
        if is_master:
            print(f"[{args.stage.upper()}] Resume từ step {start_step} (best_val_loss={best_val_loss:.4f})")
    elif args.stage == "sft":
        init_path = args.init_from or os.path.join(PretrainTrainConfig.out_dir, "latest.pt")
        if not os.path.exists(init_path):
            raise FileNotFoundError(f"SFT cần checkpoint pretrain tại '{init_path}'.")
        ckpt = torch.load(init_path, map_location=device, weights_only=False)
        raw_model.load_state_dict(ckpt["model"])
        if is_master:
            print(f"[SFT] Đã nạp trọng số Pretrain từ '{init_path}'")

    model = DDP(raw_model, device_ids=[local_rank]) if is_ddp else raw_model

    tokens_per_step = tcfg.micro_batch_size * mcfg.max_seq_len * world_size * tcfg.grad_accum_steps
    data_iter = iter(train_loader)
    epoch = 0
    if train_sampler is not None:
        train_sampler.set_epoch(epoch)

    t0 = time.time()
    model.train()

    for step in range(start_step, max_steps):
        lr = get_cosine_lr(step, warmup_steps, max_steps, tcfg.max_lr, tcfg.min_lr)
        for pg in optimizer.param_groups:
            pg["lr"] = lr

        optimizer.zero_grad(set_to_none=True)
        accum_loss = 0.0

        for micro_step in range(tcfg.grad_accum_steps):
            try:
                x, y = next(data_iter)
            except StopIteration:
                epoch += 1
                if train_sampler is not None:
                    train_sampler.set_epoch(epoch)
                data_iter = iter(train_loader)
                x, y = next(data_iter)

            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            sync_context = model.no_sync() if (is_ddp and micro_step < tcfg.grad_accum_steps - 1) else nullcontext()

            with sync_context:
                with ctx:
                    _, loss, _ = model(x, targets=y)
                    loss = loss / tcfg.grad_accum_steps
                scaler.scale(loss).backward()
                accum_loss += loss.item()

        scaler.unscale_(optimizer)
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), tcfg.grad_clip)
        scaler.step(optimizer)
        scaler.update()

        if is_master and (step + 1) % tcfg.log_interval == 0:
            dt = time.time() - t0
            tok_sec = (tokens_per_step * tcfg.log_interval) / max(dt, 1e-6)
            seen_b = ((step + 1) * tokens_per_step) / 1e9
            print(
                f"step {step+1:6d}/{max_steps} | loss {accum_loss:.4f} | lr {lr:.2e} | "
                f"gnorm {grad_norm:.2f} | {tok_sec:,.0f} tok/s | seen {seen_b:.3f}B"
            )
            t0 = time.time()

        if (step + 1) % tcfg.eval_interval == 0 or (step + 1) == max_steps:
            val_loss = evaluate(model, val_loader, tcfg.eval_batches, device, ctx, is_ddp)
            if is_master:
                ppl = math.exp(min(val_loss, 20.0))
                print(f">>> [EVAL step {step+1}] val_loss={val_loss:.4f} | ppl={ppl:.2f}")
                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    save_checkpoint(
                        os.path.join(tcfg.out_dir, "best.pt"),
                        raw_model, optimizer, scaler, step + 1, best_val_loss, mcfg,
                    )

        if is_master and ((step + 1) % tcfg.save_interval == 0 or (step + 1) == max_steps):
            save_checkpoint(latest_ckpt, raw_model, optimizer, scaler, step + 1, best_val_loss, mcfg)
            print(f">>> Đã lưu checkpoint tại {latest_ckpt} (step {step+1})")

    cleanup_ddp(is_ddp)


if __name__ == "__main__":
    main()
