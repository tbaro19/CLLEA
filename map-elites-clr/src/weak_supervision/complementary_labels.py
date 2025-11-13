"""
Complementary labels utilities and conversion functions.
"""

import torch
import torch.nn.functional as F
import numpy as np
from typing import List, Tuple, Optional, Dict


def generate_complementary_label(
    true_label: int,
    num_classes: int,
    strategy: str = 'uniform'
) -> int:
    """
    Generate a complementary label for a given true label.
    
    Args:
        true_label: Ground truth label
        num_classes: Total number of classes
        strategy: Generation strategy ('uniform', 'biased')
    
    Returns:
        Complementary label (class != true_label)
    """
    candidates = list(range(num_classes))
    candidates.remove(true_label)
    
    if strategy == 'uniform':
        return np.random.choice(candidates)
    elif strategy == 'biased':
        # Bias towards nearby classes (for ordered datasets)
        weights = np.array([1.0 / (abs(c - true_label) + 0.5) for c in candidates])
        weights = weights / weights.sum()
        return np.random.choice(candidates, p=weights)
    else:
        raise ValueError(f"Unknown strategy: {strategy}")


def complementary_to_soft_labels(
    complementary_labels: torch.Tensor,
    num_classes: int,
    temperature: float = 1.0
) -> torch.Tensor:
    """
    Convert complementary labels to soft pseudo-labels.
    
    Args:
        complementary_labels: Complementary labels (batch_size,)
        num_classes: Number of classes
        temperature: Temperature for softening
    
    Returns:
        Soft labels (batch_size, num_classes)
    """
    batch_size = complementary_labels.size(0)
    soft_labels = torch.ones(batch_size, num_classes)
    
    # Set complementary class probability to 0
    comp_one_hot = F.one_hot(complementary_labels, num_classes).float()
    soft_labels = soft_labels * (1.0 - comp_one_hot)
    
    # Normalize
    soft_labels = soft_labels / soft_labels.sum(dim=1, keepdim=True)
    
    # Apply temperature
    soft_labels = soft_labels.pow(1.0 / temperature)
    soft_labels = soft_labels / soft_labels.sum(dim=1, keepdim=True)
    
    return soft_labels


def refine_with_model_confidence(
    logits: torch.Tensor,
    complementary_labels: torch.Tensor,
    num_classes: int,
    confidence_threshold: float = 0.7
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Refine labels using model confidence.
    
    Args:
        logits: Model predictions (batch_size, num_classes)
        complementary_labels: Complementary labels (batch_size,)
        num_classes: Number of classes
        confidence_threshold: Confidence threshold for refinement
    
    Returns:
        Refined labels and confidence scores
    """
    probs = F.softmax(logits, dim=1)
    
    # Get prediction and confidence
    max_probs, predicted = probs.max(dim=1)
    
    # Create refined labels
    refined_labels = complementary_labels.clone()
    high_conf_mask = max_probs > confidence_threshold
    
    # Check if prediction is valid (not the complementary class)
    comp_one_hot = F.one_hot(complementary_labels, num_classes)
    is_not_comp = (comp_one_hot.gather(1, predicted.unsqueeze(1)).squeeze(1) == 0)
    
    # Update high confidence predictions that are not complementary
    valid_mask = high_conf_mask & is_not_comp
    refined_labels[valid_mask] = predicted[valid_mask]
    
    return refined_labels, max_probs


def compute_label_consistency(
    features: torch.Tensor,
    labels: torch.Tensor,
    k: int = 10
) -> torch.Tensor:
    """
    Compute label consistency based on k-nearest neighbors.
    
    Args:
        features: Feature embeddings (batch_size, feature_dim)
        labels: Current labels (batch_size,)
        k: Number of neighbors
    
    Returns:
        Consistency scores (batch_size,)
    """
    # Normalize features
    features = F.normalize(features, p=2, dim=1)
    
    # Compute pairwise similarities
    similarities = torch.mm(features, features.t())
    
    # Get top-k neighbors (excluding self)
    _, top_k_indices = similarities.topk(k + 1, dim=1)
    top_k_indices = top_k_indices[:, 1:]  # Exclude self
    
    # Get neighbor labels
    neighbor_labels = labels[top_k_indices]
    
    # Compute consistency (fraction of neighbors with same label)
    current_labels = labels.unsqueeze(1).expand_as(neighbor_labels)
    consistency = (neighbor_labels == current_labels).float().mean(dim=1)
    
    return consistency


def ensemble_refine(
    predictions_list: List[torch.Tensor],
    complementary_labels: torch.Tensor,
    num_classes: int,
    method: str = 'soft_voting'
) -> torch.Tensor:
    """
    Refine labels using ensemble of predictions.
    
    Args:
        predictions_list: List of prediction tensors
        complementary_labels: Complementary labels
        num_classes: Number of classes
        method: Ensemble method ('soft_voting', 'hard_voting')
    
    Returns:
        Refined labels
    """
    if method == 'soft_voting':
        # Average probabilities
        avg_probs = torch.stack([
            F.softmax(pred, dim=1) for pred in predictions_list
        ]).mean(dim=0)
        
        # Mask out complementary class
        comp_one_hot = F.one_hot(complementary_labels, num_classes).float()
        avg_probs = avg_probs * (1.0 - comp_one_hot)
        
        # Get refined labels
        refined_labels = torch.argmax(avg_probs, dim=1)
        
    elif method == 'hard_voting':
        # Majority voting
        predictions = torch.stack([
            torch.argmax(pred, dim=1) for pred in predictions_list
        ])
        
        # Count votes for each class
        votes = torch.zeros(predictions.size(1), num_classes)
        for i in range(predictions.size(1)):
            for j in range(predictions.size(0)):
                votes[i, predictions[j, i]] += 1
        
        # Mask complementary class
        comp_one_hot = F.one_hot(complementary_labels, num_classes).float()
        votes = votes * (1.0 - comp_one_hot)
        
        refined_labels = torch.argmax(votes, dim=1)
    
    else:
        raise ValueError(f"Unknown method: {method}")
    
    return refined_labels


def compute_label_entropy(logits: torch.Tensor) -> torch.Tensor:
    """
    Compute prediction entropy.
    
    Args:
        logits: Model predictions (batch_size, num_classes)
    
    Returns:
        Entropy values (batch_size,)
    """
    probs = F.softmax(logits, dim=1)
    entropy = -(probs * torch.log(probs + 1e-10)).sum(dim=1)
    return entropy


def label_smoothing(
    labels: torch.Tensor,
    num_classes: int,
    smoothing: float = 0.1
) -> torch.Tensor:
    """
    Apply label smoothing.
    
    Args:
        labels: Hard labels (batch_size,)
        num_classes: Number of classes
        smoothing: Smoothing parameter
    
    Returns:
        Smoothed labels (batch_size, num_classes)
    """
    confidence = 1.0 - smoothing
    smooth_labels = torch.full((labels.size(0), num_classes), smoothing / (num_classes - 1))
    smooth_labels.scatter_(1, labels.unsqueeze(1), confidence)
    return smooth_labels