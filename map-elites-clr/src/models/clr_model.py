"""
Complementary Label Learning (CLL) model with loss functions.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Dict, Tuple
import numpy as np


class ComplementaryLoss(nn.Module):
    """
    Complementary Cross-Entropy Loss.
    Based on: Ishida et al., "Learning from Complementary Labels", NeurIPS 2017
    """
    
    def __init__(self, num_classes: int):
        super().__init__()
        self.num_classes = num_classes
    
    def forward(self, logits: torch.Tensor, complementary_labels: torch.Tensor) -> torch.Tensor:
        """
        Args:
            logits: Model predictions (batch_size, num_classes)
            complementary_labels: Complementary labels (batch_size,)
        
        Returns:
            Loss value
        """
        # Convert logits to probabilities
        probs = F.softmax(logits, dim=1)
        
        # Create one-hot encoding for complementary labels
        comp_one_hot = F.one_hot(complementary_labels, self.num_classes).float()
        
        # Compute non-complementary probability
        non_comp_probs = 1.0 - comp_one_hot
        
        # Normalize non-complementary probabilities
        normalized_probs = (probs * non_comp_probs) / (probs * non_comp_probs).sum(dim=1, keepdim=True)
        
        # Compute loss (negative log of non-complementary probability sum)
        loss = -torch.log((probs * non_comp_probs).sum(dim=1) + 1e-10).mean()
        
        return loss


class ForwardCorrectionLoss(nn.Module):
    """Forward loss correction for complementary labels."""
    
    def __init__(self, num_classes: int):
        super().__init__()
        self.num_classes = num_classes
    
    def forward(self, logits: torch.Tensor, complementary_labels: torch.Tensor) -> torch.Tensor:
        """
        Args:
            logits: Model predictions
            complementary_labels: Complementary labels
        
        Returns:
            Loss value
        """
        # Softmax probabilities
        probs = F.softmax(logits, dim=1)
        
        # Uniform distribution over non-complementary classes
        uniform_prob = 1.0 / (self.num_classes - 1)
        
        # Create target distribution
        comp_one_hot = F.one_hot(complementary_labels, self.num_classes).float()
        target_probs = (1.0 - comp_one_hot) * uniform_prob
        
        # KL divergence
        loss = F.kl_div(probs.log(), target_probs, reduction='batchmean')
        
        return loss


class CLRModel(nn.Module):
    """
    Complementary Label Refinement Model.
    Wraps a base classifier with CLL-specific training logic.
    """
    
    def __init__(
        self,
        base_model: nn.Module,
        num_classes: int,
        loss_type: str = "complementary",
        label_smoothing: float = 0.0,
        temperature: float = 1.0
    ):
        super().__init__()
        self.base_model = base_model
        self.num_classes = num_classes
        self.loss_type = loss_type
        self.label_smoothing = label_smoothing
        self.temperature = temperature
        
        # Initialize loss function
        if loss_type == "complementary":
            self.criterion = ComplementaryLoss(num_classes)
        elif loss_type == "forward_correction":
            self.criterion = ForwardCorrectionLoss(num_classes)
        else:
            raise ValueError(f"Unknown loss type: {loss_type}")
    
    def forward(self, x: torch.Tensor, return_features: bool = False):
        """Forward pass through base model."""
        if hasattr(self.base_model, 'forward'):
            if return_features:
                return self.base_model(x, return_features=True)
            return self.base_model(x)
        return self.base_model(x)
    
    def compute_loss(
        self,
        logits: torch.Tensor,
        labels: torch.Tensor,
        is_complementary: bool = True
    ) -> torch.Tensor:
        """
        Compute loss based on label type.
        
        Args:
            logits: Model predictions
            labels: Labels (complementary or true)
            is_complementary: Whether labels are complementary
        
        Returns:
            Loss value
        """
        if is_complementary:
            return self.criterion(logits, labels)
        else:
            # Standard cross-entropy for true labels
            return F.cross_entropy(logits, labels, label_smoothing=self.label_smoothing)
    
    def predict_probs(self, x: torch.Tensor) -> torch.Tensor:
        """
        Get prediction probabilities.
        
        Args:
            x: Input images
        
        Returns:
            Class probabilities
        """
        logits = self.forward(x)
        probs = F.softmax(logits / self.temperature, dim=1)
        return probs
    
    def predict(self, x: torch.Tensor) -> torch.Tensor:
        """
        Get predicted classes.
        
        Args:
            x: Input images
        
        Returns:
            Predicted class indices
        """
        probs = self.predict_probs(x)
        return torch.argmax(probs, dim=1)
    
    def refine_labels(
        self,
        dataloader: torch.utils.data.DataLoader,
        device: str = 'cuda'
    ) -> Dict[int, torch.Tensor]:
        """
        Generate refined pseudo-labels using current model.
        
        Args:
            dataloader: Data loader
            device: Device to use
        
        Returns:
            Dictionary mapping sample indices to refined labels
        """
        self.eval()
        refined_labels = {}
        
        with torch.no_grad():
            for batch in dataloader:
                images = batch['image'].to(device)
                indices = batch['index']
                
                # Get predictions
                probs = self.predict_probs(images)
                pseudo_labels = torch.argmax(probs, dim=1)
                
                # Store refined labels
                for idx, label in zip(indices.cpu().numpy(), pseudo_labels.cpu().numpy()):
                    refined_labels[int(idx)] = label
        
        return refined_labels
    
    def get_embedding(self, x: torch.Tensor) -> torch.Tensor:
        """
        Extract feature embeddings.
        
        Args:
            x: Input images
        
        Returns:
            Feature embeddings
        """
        if hasattr(self.base_model, 'extract_features'):
            return self.base_model.extract_features(x)
        else:
            # Fallback: use logits as embeddings
            return self.forward(x)


def create_clr_model(
    base_model: nn.Module,
    num_classes: int,
    loss_type: str = "complementary",
    **kwargs
) -> CLRModel:
    """
    Factory function to create CLR model.
    
    Args:
        base_model: Base classifier
        num_classes: Number of classes
        loss_type: Type of loss function
        **kwargs: Additional arguments
    
    Returns:
        CLR model
    """
    return CLRModel(
        base_model=base_model,
        num_classes=num_classes,
        loss_type=loss_type,
        **kwargs
    )