import os
from typing import List, Tuple, Optional
from PIL import Image
import torch
from torchvision import transforms


def extract_patches_from_image(
    image_path: str,
    patch_size: int = 224,
    stride: int = 224,
    save_dir: Optional[str] = None,
) -> List[Image.Image]:
    image = Image.open(image_path).convert("RGB")
    width, height = image.size
    patches: List[Image.Image] = []

    for top in range(0, height - patch_size + 1, stride):
        for left in range(0, width - patch_size + 1, stride):
            patch = image.crop((left, top, left + patch_size, top + patch_size))
            patches.append(patch)

    if save_dir is not None:
        os.makedirs(save_dir, exist_ok=True)
        base = os.path.splitext(os.path.basename(image_path))[0]
        for i, p in enumerate(patches):
            p.save(os.path.join(save_dir, f"{base}_patch_{i:05d}.png"))

    return patches


def load_checkpoint(model: torch.nn.Module, checkpoint_path: str, device: torch.device) -> torch.nn.Module:
    state = torch.load(checkpoint_path, map_location=device)
    key = "model_state_dict" if "model_state_dict" in state else None
    if key is None:
        model.load_state_dict(state)
    else:
        model.load_state_dict(state[key])
    model.to(device)
    model.eval()
    return model


def predict_image(image_path: str, checkpoint_path: str, patch_size: int = 224, stride: int = 224) -> Tuple[int, float]:
    from src.model import get_model

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = get_model(num_classes=2, pretrained=False)
    model = load_checkpoint(model, checkpoint_path, device)

    patches = extract_patches_from_image(image_path, patch_size=patch_size, stride=stride)
    tfm = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    with torch.no_grad():
        logits_list = []
        for p in patches:
            x = tfm(p).unsqueeze(0).to(device)
            logits = model(x)
            logits_list.append(logits.softmax(dim=1))
        if not logits_list:
            raise ValueError("No patches extracted from image")
        probs = torch.stack(logits_list, dim=0).mean(dim=0)
        prob_malignant = probs.squeeze(0)[1].item()
        pred = int(prob_malignant >= 0.5)
        return pred, prob_malignant
