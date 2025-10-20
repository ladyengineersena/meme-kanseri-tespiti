from typing import Tuple
from torchvision import transforms, datasets
from torch.utils.data import DataLoader


def get_dataloaders(data_root: str, patch_size: int = 224, batch_size: int = 64, num_workers: int = 4) -> Tuple[DataLoader, DataLoader, DataLoader]:
    normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])

    train_tfms = transforms.Compose([
        transforms.RandomResizedCrop(patch_size, scale=(0.7, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1, hue=0.02),
        transforms.ToTensor(),
        normalize,
    ])

    eval_tfms = transforms.Compose([
        transforms.Resize(patch_size + 32),
        transforms.CenterCrop(patch_size),
        transforms.ToTensor(),
        normalize,
    ])

    train_ds = datasets.ImageFolder(f"{data_root}/train", transform=train_tfms)
    val_ds = datasets.ImageFolder(f"{data_root}/val", transform=eval_tfms)
    test_ds = datasets.ImageFolder(f"{data_root}/test", transform=eval_tfms)

    train_dl = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=True)
    val_dl = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)
    test_dl = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)

    return train_dl, val_dl, test_dl
