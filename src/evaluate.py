import argparse
import torch
from sklearn.metrics import accuracy_score, roc_auc_score, confusion_matrix, classification_report
from tqdm import tqdm

from src.data import get_dataloaders
from src.model import get_model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--patch-size", type=int, default=224)
    parser.add_argument("--num-workers", type=int, default=4)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _, _, test_dl = get_dataloaders(args.data_root, patch_size=args.patch_size, batch_size=args.batch_size, num_workers=args.num_workers)

    model = get_model(num_classes=2, pretrained=False)
    state = torch.load(args.checkpoint, map_location=device)
    key = "model_state_dict" if "model_state_dict" in state else None
    model.load_state_dict(state[key] if key else state)
    model.to(device)
    model.eval()

    all_probs = []
    all_targets = []

    with torch.no_grad():
        for images, targets in tqdm(test_dl, desc="test"):
            images = images.to(device, non_blocking=True)
            logits = model(images)
            probs = logits.softmax(dim=1)[:, 1].detach().cpu()
            all_probs.extend(probs.tolist())
            all_targets.extend(targets.tolist())

    preds = [1 if p >= 0.5 else 0 for p in all_probs]
    acc = accuracy_score(all_targets, preds)
    try:
        auc = roc_auc_score(all_targets, all_probs)
    except ValueError:
        auc = float("nan")
    cm = confusion_matrix(all_targets, preds)
    report = classification_report(all_targets, preds, target_names=["benign", "malignant"]) 

    print({"accuracy": float(acc), "auc": float(auc)})
    print("Confusion Matrix:\n", cm)
    print("Classification Report:\n", report)


if __name__ == "__main__":
    main()
