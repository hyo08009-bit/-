"""Stage 2: ResNet18 waste classification, for the course evaluation server.

PyTorch state_dict is loaded from weights_path; no network download or training.
The training pipeline used torchvision ResNet18 with ImageNet pretrained weights,
followed by training on the garbage-classification dataset.
"""

import torch
from torch import nn
from torchvision import models, transforms

CLASSES = [
    "battery", "biological", "brown-glass", "cardboard", "clothes",
    "green-glass", "metal", "paper", "plastic", "shoes", "trash", "white-glass"
]

IMG_SIZE = 224
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]


def load_model(weights_path, device):
    # The evaluator does not download pretrained ImageNet weights.
    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, len(CLASSES))
    state = torch.load(weights_path, map_location="cpu", weights_only=True)
    model.load_state_dict(state, strict=True)
    return model


def get_transform():
    # Match the validation/test preprocessing used during Stage 2 training.
    return transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])
