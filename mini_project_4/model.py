"""
CNN Model implementation using ResNet-50 for image classification and feature extraction.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models

class ResNet50Model(nn.Module):
    """
    ResNet-50 CNN Model for fine-tuning product classification
    and extracting L2-normalized image feature vectors.
    """
    def __init__(self, num_classes: int = 12, pretrained: bool = True):
        super(ResNet50Model, self).__init__()
        weights = models.ResNet50_Weights.DEFAULT if pretrained else None
        
        # Load ResNet-50 architecture
        resnet = models.resnet50(weights=weights)
        in_features = resnet.fc.in_features  # 2048 for ResNet-50
        
        # Separate feature extractor layers and classification head
        self.features = nn.Sequential(*list(resnet.children())[:-1])
        self.fc = nn.Linear(in_features, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Pass through feature layers
        x = self.features(x)
        x = torch.flatten(x, 1)
        # Pass through final FC classification layer
        logits = self.fc(x)
        return logits

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        # Extract 2048-dim feature vector and apply L2 normalization
        x = self.features(x)
        features = torch.flatten(x, 1)
        return F.normalize(features, p=2, dim=1)
