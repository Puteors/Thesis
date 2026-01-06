import torch.nn as nn
from torchvision import models
from .fastkan import FastKAN


def build_model(name: str, num_classes: int, freeze_backbone: bool = False):
    """Build a specified model with the correct classifier layer.

    Args:
        name (str): Name of the architecture to build.
        num_classes (int): Number of output classes.

    Returns:
        torch.nn.Module: The constructed model.
    """
    name = name.lower()

    if name == "densenet":
        m = models.densenet121(weights="DEFAULT")
        if freeze_backbone:
            for p in m.features.parameters():
                p.requires_grad = False
        m.classifier = nn.Linear(m.classifier.in_features, num_classes)
        return m

    if name == "convnext":
        m = models.convnext_tiny(weights="DEFAULT")
        if freeze_backbone:
            for p in m.features.parameters():
                p.requires_grad = False
        # Replace the last linear layer in the classifier
        m.classifier[-1] = nn.Linear(m.classifier[-1].in_features, num_classes)
        return m

    if name == "efficientnet":
        m = models.efficientnet_b0(weights="DEFAULT")
        if freeze_backbone:
            for p in m.features.parameters():
                p.requires_grad = False
        m.classifier[-1] = nn.Linear(m.classifier[-1].in_features, num_classes)
        return m

    if name == "alexnet":
        m = models.alexnet(weights="DEFAULT")
        if freeze_backbone:
            for p in m.features.parameters():
                p.requires_grad = False
        m.classifier[-1] = nn.Linear(m.classifier[-1].in_features, num_classes)
        return m

    if name == "cnn_fastkan":
        # Use EfficientNet as a backbone and replace the classifier with a FastKAN head.
        backbone = models.efficientnet_b0(weights="DEFAULT")
        in_dim = backbone.classifier[-1].in_features
        # Optionally freeze backbone features
        if freeze_backbone:
            for p in backbone.features.parameters():
                p.requires_grad = False
        # Replace classifier with a FastKAN head using layers_hidden
        backbone.classifier = FastKAN(layers_hidden=[in_dim, 256, num_classes])
        return backbone

    raise ValueError(f"Unknown model {name}")