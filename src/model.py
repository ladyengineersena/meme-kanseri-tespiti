from torchvision.models import resnet18
import torch.nn as nn


def get_model(num_classes: int = 2, pretrained: bool = True) -> nn.Module:
    model = resnet18(weights="IMAGENET1K_V1" if pretrained else None)
    in_features = model.fc.in_features
    model.fc = nn.Sequential(
        nn.Dropout(p=0.2),
        nn.Linear(in_features, num_classes),
    )
    return model
