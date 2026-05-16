from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Iterable, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
try:
    from torch.amp import GradScaler, autocast

    _AMP_DEVICE = "cuda"
except ImportError: 
    from torch.cuda.amp import GradScaler, autocast

    _AMP_DEVICE = None
from torch.utils.data import DataLoader, Subset

if __package__ is None:
    sys.path.append(str(Path(__file__).resolve().parents[2]))

from src.data.npz_dataset import NpzArrayDataset, NpzFolderDataset
from src.data.simp_solver import compute_compliance
from src.models.resunet import ResUNet


def seed_everything(seed: int) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)


def tv_loss(prob: torch.Tensor) -> torch.Tensor:
    dh = torch.abs(prob[:, :, 1:, :] - prob[:, :, :-1, :]).mean()
    dw = torch.abs(prob[:, :, :, 1:] - prob[:, :, :, :-1]).mean()
    return dh + dw


def closing_loss(prob: torch.Tensor, kernel: int) -> torch.Tensor:
    pad = kernel // 2
    dilated = F.max_pool2d(prob, kernel, stride=1, padding=pad)
    eroded = -F.max_pool2d(-dilated, kernel, stride=1, padding=pad)
    return torch.relu(eroded - prob).mean()


def volume_fraction_loss(prob: torch.Tensor, target: float) -> torch.Tensor:
    vol = prob.mean(dim=(1, 2, 3))
    return ((vol - target) ** 2).mean()


def split_indices(count: int, val_split: float, test_split: float, seed: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    if val_split + test_split >= 1.0:
        raise ValueError("val_split + test_split must be < 1")
    rng = np.random.default_rng(seed)
    indices = rng.permutation(count)
    n_test = int(count * test_split)
    n_val = int(count * val_split)
    test_idx = indices[:n_test]
    val_idx = indices[n_test : n_test + n_val]
    train_idx = indices[n_test + n_val :]
    return train_idx, val_idx, test_idx


def compute_iou_dice(pred: torch.Tensor, target: torch.Tensor) -> Tuple[float, float]:
    pred = pred.bool()
    target = target.bool()
    intersection = (pred & target).sum().item()
    union = (pred | target).sum().item()
    iou = intersection / (union + 1e-8)
    dice = (2 * intersection) / (pred.sum().item() + target.sum().item() + 1e-8)
    return float(iou), float(dice)


@torch.no_grad()
def eval_metrics(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    threshold: float,
    base_loss: nn.Module,
) -> Tuple[float, float, float, float]:
    model.eval()
    total_loss = 0.0
    total_iou = 0.0
    total_dice = 0.0
    total_vf = 0.0
    count = 0

    for logits, targets in _iter_preds(model, loader, device):
        if not (torch.isfinite(logits).all() and torch.isfinite(targets).all()):
            continue
        total_loss += base_loss(logits, targets).item()
        prob = torch.sigmoid(logits)
        pred = prob >= threshold
        tgt = targets >= 0.5
        iou, dice = compute_iou_dice(pred, tgt)
        total_iou += iou
        total_dice += dice
        total_vf += torch.abs(prob.mean() - targets.mean()).item()
        count += 1

    if count == 0:
        return 0.0, 0.0, 0.0, 0.0
    return total_loss / count, total_iou / count, total_dice / count, total_vf / count


@torch.no_grad()
def _iter_preds(model: nn.Module, loader: DataLoader, device: torch.device) -> Iterable[Tuple[torch.Tensor, torch.Tensor]]:
    for x, y in loader:
        x = x.to(device)
        y = y.to(device)
        logits = model(x)
        yield logits, y


@torch.no_grad()
def eval_fea(
    model: nn.Module,
    dataset: torch.utils.data.Dataset,
    device: torch.device,
    samples: int,
    seed: int,
) -> Tuple[float, int]:
    if samples <= 0:
        return 0.0, 0
    rng = np.random.default_rng(seed)
    total = min(samples, len(dataset))
    indices = rng.choice(len(dataset), size=total, replace=False)
    ratios = []
    skipped = 0
    for idx in indices:
        x, y = dataset[idx]
        with torch.no_grad():
            logits = model(x[None, ...].to(device))
            prob = torch.sigmoid(logits).cpu().numpy()[0, 0]

        bc_tensor = x.numpy()
        target_density = y.numpy()[0]
        try:
            c_pred = compute_compliance(prob, bc_tensor)
            c_true = compute_compliance(target_density, bc_tensor)
            if np.isfinite(c_pred) and np.isfinite(c_true):
                ratios.append(c_pred / (c_true + 1e-12))
            else:
                skipped += 1
        except Exception:
            skipped += 1

    if not ratios:
        return 0.0, skipped
    return float(np.mean(ratios)), skipped


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True, help="Path to dataset .npz")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--out", default="", help="Output .pt path")
    parser.add_argument("--save-dir", default="checkpoints", help="Checkpoint directory")
    parser.add_argument("--run-name", default="resunet", help="Run name prefix")
    parser.add_argument("--loss", choices=["bce", "mse"], default="bce")
    parser.add_argument("--volfrac", type=float, default=0.4)
    parser.add_argument("--lambda-vol", type=float, default=0.1)
    parser.add_argument("--lambda-tv", type=float, default=0.01)
    parser.add_argument("--lambda-close", type=float, default=0.02)
    parser.add_argument("--close-kernel", type=int, default=5)
    parser.add_argument("--base", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--val-split", type=float, default=0.1)
    parser.add_argument("--test-split", type=float, default=0.0)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--cache-size", type=int, default=0)
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--grad-clip", type=float, default=0.0)
    parser.add_argument("--resume", default="", help="Checkpoint to resume")
    parser.add_argument("--fea-every", type=int, default=5)
    parser.add_argument("--fea-samples", type=int, default=8)
    parser.add_argument("--pos-weight", type=float, default=0.0)
    parser.add_argument("--clip-target", action="store_true", help="Clamp targets to [0, 1]")
    args = parser.parse_args()

    seed_everything(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_path = Path(args.data)
    if data_path.is_dir():
        dataset = NpzFolderDataset(data_path, cache_size=args.cache_size)
    else:
        dataset = NpzArrayDataset(data_path)

    train_idx, val_idx, test_idx = split_indices(len(dataset), args.val_split, args.test_split, args.seed)
    train_ds = Subset(dataset, train_idx)
    val_ds = Subset(dataset, val_idx) if len(val_idx) else None
    test_ds = Subset(dataset, test_idx) if len(test_idx) else None

    train_loader = DataLoader(train_ds, batch_size=args.batch, shuffle=True, num_workers=args.num_workers)
    val_loader = (
        DataLoader(val_ds, batch_size=args.batch, shuffle=False, num_workers=args.num_workers)
        if val_ds is not None
        else None
    )

    model = ResUNet(in_ch=4, out_ch=1, base=args.base).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    pos_weight = None
    if args.loss == "bce" and args.pos_weight > 0:
        pos_weight = torch.tensor([args.pos_weight], device=device)
    elif args.loss == "bce" and args.pos_weight == 0:
        ratio = (1.0 - args.volfrac) / max(args.volfrac, 1e-6)
        pos_weight = torch.tensor([ratio], device=device)

    if args.loss == "bce":
        base_loss = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    else:
        base_loss = nn.MSELoss()

    scaler = GradScaler(enabled=args.amp and device.type == "cuda")
    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    best_path = save_dir / f"{args.run_name}_best.pt"
    last_path = save_dir / f"{args.run_name}_last.pt"
    start_epoch = 1
    best_loss = float("inf")

    if args.resume:
        ckpt = torch.load(args.resume, map_location=device)
        model.load_state_dict(ckpt["state_dict"])
        optimizer.load_state_dict(ckpt["optimizer"])
        scaler.load_state_dict(ckpt.get("scaler", {}))
        start_epoch = int(ckpt.get("epoch", 0)) + 1
        best_loss = float(ckpt.get("best_loss", best_loss))

    for epoch in range(start_epoch, args.epochs + 1):
        model.train()
        epoch_loss = 0.0
        steps = 0
        for x, y in train_loader:
            x = x.to(device)
            y = y.to(device)
            if args.clip_target:
                y = y.clamp(0.0, 1.0)
            if not (torch.isfinite(x).all() and torch.isfinite(y).all()):
                continue
            optimizer.zero_grad(set_to_none=True)

            if _AMP_DEVICE is None:
                amp_ctx = autocast(enabled=scaler.is_enabled())
            else:
                amp_ctx = autocast(device_type=_AMP_DEVICE, enabled=scaler.is_enabled())

            with amp_ctx:
                logits = model(x)
                loss = base_loss(logits, y)
                prob = torch.sigmoid(logits)
                loss = loss + args.lambda_vol * volume_fraction_loss(prob, args.volfrac)
                loss = loss + args.lambda_tv * tv_loss(prob)
                if args.lambda_close > 0:
                    loss = loss + args.lambda_close * closing_loss(prob, args.close_kernel)

            if not torch.isfinite(loss).all():
                continue

            scaler.scale(loss).backward()
            if args.grad_clip > 0:
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            scaler.step(optimizer)
            scaler.update()
            epoch_loss += loss.item()
            steps += 1

        avg = epoch_loss / max(1, steps)

        val_loss = float("inf")
        val_iou = 0.0
        val_dice = 0.0
        val_vf = 0.0
        if val_loader is not None:
            val_loss, val_iou, val_dice, val_vf = eval_metrics(
                model, val_loader, device, args.threshold, base_loss
            )

        if val_loss < best_loss:
            best_loss = val_loss
            torch.save(
                {
                    "state_dict": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "scaler": scaler.state_dict(),
                    "epoch": epoch,
                    "best_loss": best_loss,
                    "base": args.base,
                },
                best_path,
            )

        torch.save(
            {
                "state_dict": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scaler": scaler.state_dict(),
                "epoch": epoch,
                "best_loss": best_loss,
                "base": args.base,
            },
            last_path,
        )

        fea_ratio = 0.0
        fea_skipped = 0
        if val_ds is not None and args.fea_every > 0 and epoch % args.fea_every == 0:
            fea_ratio, fea_skipped = eval_fea(model, val_ds, device, args.fea_samples, args.seed + epoch)

        print(
            " ".join(
                [
                    f"epoch={epoch:03d}",
                    f"train_loss={avg:.6f}",
                    f"val_loss={val_loss:.6f}",
                    f"iou={val_iou:.4f}",
                    f"dice={val_dice:.4f}",
                    f"vf_err={val_vf:.4f}",
                    f"fea_ratio={fea_ratio:.4f}",
                    f"fea_skip={fea_skipped}",
                ]
            )
        )

    if args.out:
        torch.save({"state_dict": model.state_dict(), "base": args.base}, args.out)
        print(f"Saved checkpoint to {args.out}")


if __name__ == "__main__":
    main()
