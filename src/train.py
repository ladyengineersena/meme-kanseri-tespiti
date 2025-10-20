import argparse
import os
from typing import Dict

import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from sklearn.metrics import accuracy_score, roc_auc_score
from tqdm import tqdm

from src.data import get_dataloaders
from src.model import get_model


def train_one_epoch(model: nn.Module, loader, criterion, optimizer, device: torch.device) -> Dict[str, float]:
    model.train()
    losses = []
    all_preds = []
    all_targets = []

    for images, targets in tqdm(loader, desc="train", leave=False):
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        logits = model(images)
        loss = criterion(logits, targets)
        loss.backward()
        optimizer.step()

        losses.append(loss.item())
        preds = logits.softmax(dim=1)[:, 1].detach().cpu()
        all_preds.extend(preds.tolist())
        all_targets.extend(targets.detach().cpu().tolist())

    acc = accuracy_score(all_targets, [1 if p >= 0.5 else 0 for p in all_preds])
    try:
        auc = roc_auc_score(all_targets, all_preds)
    except ValueError:
        auc = float("nan")
    return {"loss": float(sum(l for l in losses) / max(1, len(losses))), "acc": float(acc), "auc": float(auc)}


def evaluate(model: nn.Module, loader, criterion, device: torch.device) -> Dict[str, float]:
    model.eval()
    losses = []
    all_preds = []
    all_targets = []

    with torch.no_grad():
        for images, targets in tqdm(loader, desc="val", leave=False):
            images = images.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)

            logits = model(images)
            loss = criterion(logits, targets)
            losses.append(loss.item())

            preds = logits.softmax(dim=1)[:, 1].detach().cpu()
            all_preds.extend(preds.tolist())
            all_targets.extend(targets.detach().cpu().tolist())

    acc = accuracy_score(all_targets, [1 if p >= 0.5 else 0 for p in all_preds])
    try:
        auc = roc_auc_score(all_targets, all_preds)
    except ValueError:
        auc = float("nan")
    return {"loss": float(sum(l for l in losses) / max(1, len(losses))), "acc": float(acc), "auc": float(auc)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--patch-size", type=int, default=224)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--out-dir", type=str, default="outputs")
    parser.add_argument("--pretrained", action="store_true")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_dl, val_dl, _ = get_dataloaders(args.data_root, patch_size=args.patch_size, batch_size=args.batch_size, num_workers=args.num_workers)

    model = get_model(num_classes=2, pretrained=args.pretrained).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs)

    best_auc = -1.0
    epochs_no_improve = 0
    patience = 5

    for epoch in range(1, args.epochs + 1):
        print(f"Epoch {epoch}/{args.epochs}")
        train_metrics = train_one_epoch(model, train_dl, criterion, optimizer, device)
        val_metrics = evaluate(model, val_dl, criterion, device)
        scheduler.step()

        print({"train": train_metrics, "val": val_metrics})

        if val_metrics["auc"] > best_auc:
            best_auc = val_metrics["auc"]
            epochs_no_improve = 0
            torch.save({"model_state_dict": model.state_dict(), "val_auc": best_auc}, os.path.join(args.out_dir, "best.pt"))
            print(f"Saved new best checkpoint with AUC={best_auc:.4f}")
        else:
            epochs_no_improve += 1

        if epochs_no_improve >= patience:
            print("Early stopping due to no improvement in validation AUC")
            break

    torch.save({"model_state_dict": model.state_dict(), "val_auc": best_auc}, os.path.join(args.out_dir, "last.pt"))


if __name__ == "__main__":
    main()
