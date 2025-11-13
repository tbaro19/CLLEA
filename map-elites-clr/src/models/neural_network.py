"""
Neural network models for complementary label learning.
Includes ResNet, VGG, and other architectures.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models
from typing import Optional, List


class BaseClassifier(nn.Module):
    """Base classifier with common functionality."""
    
    def __init__(self, num_classes: int, dropout_rate: float = 0.5):
        super().__init__()
        self.num_classes = num_classes
        self.dropout_rate = dropout_rate
    
    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        """Extract feature embeddings (to be implemented by subclasses)."""
        raise NotImplementedError
    
    def get_embedding_dim(self) -> int:
        """Get dimension of feature embeddings."""
        raise NotImplementedError


class ResNetClassifier(BaseClassifier):
    """ResNet-based classifier."""
    
    def __init__(
        self,
        num_classes: int,
        model_name: str = "resnet18",
        pretrained: bool = True,
        dropout_rate: float = 0.5
    ):
        super().__init__(num_classes, dropout_rate)
        
        # Load pretrained ResNet
        if model_name == "resnet18":
            self.backbone = models.resnet18(pretrained=pretrained)
            feature_dim = 512
        elif model_name == "resnet34":
            self.backbone = models.resnet34(pretrained=pretrained)
            feature_dim = 512
        elif model_name == "resnet50":
            self.backbone = models.resnet50(pretrained=pretrained)
            feature_dim = 2048
        else:
            raise ValueError(f"Unsupported model: {model_name}")
        
        self.feature_dim = feature_dim
        
        # Remove the original FC layer
        self.backbone.fc = nn.Identity()
        
        # Add custom classifier head
        self.classifier = nn.Sequential(
            nn.Dropout(dropout_rate),
            nn.Linear(feature_dim, num_classes)
        )
    
    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        """Extract feature embeddings."""
        return self.backbone(x)
    
    def forward(self, x: torch.Tensor, return_features: bool = False):
        """
        Forward pass.
        
        Args:
            x: Input images
            return_features: Whether to return features along with logits
        
        Returns:
            logits or (logits, features)
        """
        features = self.extract_features(x)
        logits = self.classifier(features)
        
        if return_features:
            return logits, features
        return logits
    
    def get_embedding_dim(self) -> int:
        return self.feature_dim


class VGGClassifier(BaseClassifier):
    """VGG-based classifier."""
    
    def __init__(
        self,
        num_classes: int,
        model_name: str = "vgg16",
        pretrained: bool = True,
        dropout_rate: float = 0.5
    ):
        super().__init__(num_classes, dropout_rate)
        
        # Load pretrained VGG
        if model_name == "vgg16":
            self.backbone = models.vgg16(pretrained=pretrained)
        elif model_name == "vgg19":
            self.backbone = models.vgg19(pretrained=pretrained)
        else:
            raise ValueError(f"Unsupported model: {model_name}")
        
        self.feature_dim = 4096
        
        # Modify classifier
        self.backbone.classifier = nn.Sequential(
            nn.Linear(512 * 7 * 7, 4096),
            nn.ReLU(True),
            nn.Dropout(dropout_rate),
            nn.Linear(4096, 4096),
            nn.ReLU(True),
            nn.Dropout(dropout_rate),
        )
        
        self.fc = nn.Linear(4096, num_classes)
    
    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        """Extract feature embeddings."""
        x = self.backbone.features(x)
        x = self.backbone.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.backbone.classifier(x)
        return x
    
    def forward(self, x: torch.Tensor, return_features: bool = False):
        features = self.extract_features(x)
        logits = self.fc(features)
        
        if return_features:
            return logits, features
        return logits
    
    def get_embedding_dim(self) -> int:
        return self.feature_dim


class SimpleCNN(BaseClassifier):
    """Simple CNN for quick experiments."""
    
    def __init__(self, num_classes: int, dropout_rate: float = 0.5):
        super().__init__(num_classes, dropout_rate)
        
        self.features = nn.Sequential(
            # Conv block 1
            nn.Conv2d(3, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            
            # Conv block 2
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            
            # Conv block 3
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )
        
        self.feature_dim = 256 * 28 * 28  # For 224x224 input
        
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Dropout(dropout_rate),
            nn.Linear(256, num_classes)
        )
    
    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = F.adaptive_avg_pool2d(x, (1, 1))
        x = torch.flatten(x, 1)
        return x
    
    def forward(self, x: torch.Tensor, return_features: bool = False):
        features = self.extract_features(x)
        logits = self.classifier[-1](F.dropout(features, p=self.dropout_rate, training=self.training))
        
        if return_features:
            return logits, features
        return logits
    
    def get_embedding_dim(self) -> int:
        return 256


def create_model(
    model_name: str,
    num_classes: int,
    pretrained: bool = True,
    dropout_rate: float = 0.5
) -> BaseClassifier:
    """
    Factory function to create models.
    
    Args:
        model_name: Name of the model architecture
        num_classes: Number of output classes
        pretrained: Whether to use pretrained weights
        dropout_rate: Dropout rate
    
    Returns:
        Initialized model
    """
    if "resnet" in model_name.lower():
        return ResNetClassifier(
            num_classes=num_classes,
            model_name=model_name,
            pretrained=pretrained,
            dropout_rate=dropout_rate
        )
    elif "vgg" in model_name.lower():
        return VGGClassifier(
            num_classes=num_classes,
            model_name=model_name,
            pretrained=pretrained,
            dropout_rate=dropout_rate
        )
    elif model_name.lower() == "simplecnn":
        return SimpleCNN(
            num_classes=num_classes,
            dropout_rate=dropout_rate
        )
    else:
        raise ValueError(f"Unsupported model: {model_name}")