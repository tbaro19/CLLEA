"""
Label refinement policies for MAP-Elites evolution.
"""

import torch
import torch.nn.functional as F
import numpy as np
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, field
import copy

from .complementary_labels import (
    complementary_to_soft_labels,
    refine_with_model_confidence,
    compute_label_consistency,
    compute_label_entropy
)


@dataclass
class RefinementPolicy:
    """
    Label refinement policy for MAP-Elites.
    Each policy represents a strategy for converting complementary labels to pseudo-labels.
    """
    # Policy parameters (genes for evolution)
    confidence_threshold: float = 0.7
    temperature: float = 1.0
    neighbor_k: int = 10
    mixup_alpha: float = 0.2
    label_smoothing: float = 0.1
    consistency_weight: float = 0.5
    
    # Policy type
    policy_type: str = "hybrid"  # "confidence", "neighbor", "hybrid"
    
    # Behavioral descriptors (computed during evaluation)
    entropy: float = 0.0
    consistency: float = 0.0
    confidence: float = 0.0
    
    # Performance metrics
    fitness: float = 0.0
    
    def clone(self) -> "RefinementPolicy":
        """Create a deep copy of the policy."""
        return copy.deepcopy(self)
    
    def mutate(self, mutation_rate: float = 0.1, mutation_strength: float = 0.2):
        """
        Mutate policy parameters.
        
        Args:
            mutation_rate: Probability of mutating each parameter
            mutation_strength: Magnitude of mutation
        """
        if np.random.rand() < mutation_rate:
            self.confidence_threshold = np.clip(
                self.confidence_threshold + np.random.normal(0, mutation_strength),
                0.5, 0.95
            )
        
        if np.random.rand() < mutation_rate:
            self.temperature = np.clip(
                self.temperature + np.random.normal(0, mutation_strength),
                0.5, 2.0
            )
        
        if np.random.rand() < mutation_rate:
            self.neighbor_k = int(np.clip(
                self.neighbor_k + np.random.randint(-5, 6),
                5, 50
            ))
        
        if np.random.rand() < mutation_rate:
            self.mixup_alpha = np.clip(
                self.mixup_alpha + np.random.normal(0, mutation_strength),
                0.0, 1.0
            )
        
        if np.random.rand() < mutation_rate:
            self.label_smoothing = np.clip(
                self.label_smoothing + np.random.normal(0, mutation_strength * 0.5),
                0.0, 0.3
            )
        
        if np.random.rand() < mutation_rate:
            self.consistency_weight = np.clip(
                self.consistency_weight + np.random.normal(0, mutation_strength),
                0.0, 1.0
            )
        
        # Occasionally change policy type
        if np.random.rand() < mutation_rate * 0.1:
            self.policy_type = np.random.choice(["confidence", "neighbor", "hybrid"])
    
    def to_dict(self) -> Dict:
        """Convert policy to dictionary."""
        return {
            'confidence_threshold': self.confidence_threshold,
            'temperature': self.temperature,
            'neighbor_k': self.neighbor_k,
            'mixup_alpha': self.mixup_alpha,
            'label_smoothing': self.label_smoothing,
            'consistency_weight': self.consistency_weight,
            'policy_type': self.policy_type,
            'entropy': self.entropy,
            'consistency': self.consistency,
            'confidence': self.confidence,
            'fitness': self.fitness
        }


class LabelRefiner:
    """
    Label refiner that applies refinement policies to generate pseudo-labels.
    """
    
    def __init__(
        self,
        model: torch.nn.Module,
        num_classes: int,
        device: str = 'cuda'
    ):
        self.model = model
        self.num_classes = num_classes
        self.device = device
    
    def refine_batch(
        self,
        images: torch.Tensor,
        complementary_labels: torch.Tensor,
        policy: RefinementPolicy,
        features: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, Dict]:
        """
        Refine labels for a batch using a specific policy.
        
        Args:
            images: Input images
            complementary_labels: Complementary labels
            policy: Refinement policy to apply
            features: Pre-computed features (optional)
        
        Returns:
            Refined labels and diagnostic information
        """
        with torch.no_grad():
            # Get model predictions
            if features is None:
                if hasattr(self.model, 'forward'):
                    logits, features = self.model(images, return_features=True)
                else:
                    logits = self.model(images)
                    features = logits  # Fallback
            else:
                logits = self.model(images)
            
            # Apply policy-specific refinement
            if policy.policy_type == "confidence":
                refined_labels, confidences = refine_with_model_confidence(
                    logits,
                    complementary_labels,
                    self.num_classes,
                    policy.confidence_threshold
                )
            
            elif policy.policy_type == "neighbor":
                # Use neighbor consistency
                soft_labels = complementary_to_soft_labels(
                    complementary_labels,
                    self.num_classes,
                    policy.temperature
                )
                refined_labels = torch.argmax(soft_labels, dim=1)
                confidences = soft_labels.max(dim=1)[0]
            
            elif policy.policy_type == "hybrid":
                # Combine confidence and neighbor approaches
                refined_conf, conf_scores = refine_with_model_confidence(
                    logits,
                    complementary_labels,
                    self.num_classes,
                    policy.confidence_threshold
                )
                
                soft_labels = complementary_to_soft_labels(
                    complementary_labels,
                    self.num_classes,
                    policy.temperature
                )
                
                # Weighted combination
                weight = policy.consistency_weight
                combined_probs = weight * F.softmax(logits, dim=1) + (1 - weight) * soft_labels
                refined_labels = torch.argmax(combined_probs, dim=1)
                confidences = combined_probs.max(dim=1)[0]
            
            else:
                raise ValueError(f"Unknown policy type: {policy.policy_type}")
            
            # Compute diagnostic metrics
            entropy = compute_label_entropy(logits).mean().item()
            confidence = confidences.mean().item()
            
            diagnostics = {
                'entropy': entropy,
                'confidence': confidence,
                'refined_labels': refined_labels
            }
            
            return refined_labels, diagnostics
    
    def refine_dataset(
        self,
        dataloader: torch.utils.data.DataLoader,
        policy: RefinementPolicy
    ) -> Dict[int, int]:
        """
        Refine labels for entire dataset using a policy.
        
        Args:
            dataloader: Data loader
            policy: Refinement policy
        
        Returns:
            Dictionary mapping sample indices to refined labels
        """
        self.model.eval()
        refined_labels_dict = {}
        all_entropy = []
        all_confidence = []
        
        with torch.no_grad():
            for batch in dataloader:
                images = batch['image'].to(self.device)
                comp_labels = batch['complementary_label'].to(self.device)
                indices = batch['index']
                
                refined_labels, diagnostics = self.refine_batch(
                    images, comp_labels, policy
                )
                
                # Store refined labels
                for idx, label in zip(indices.cpu().numpy(), refined_labels.cpu().numpy()):
                    refined_labels_dict[int(idx)] = int(label)
                
                all_entropy.append(diagnostics['entropy'])
                all_confidence.append(diagnostics['confidence'])
        
        # Update policy descriptors
        policy.entropy = np.mean(all_entropy)
        policy.confidence = np.mean(all_confidence)
        
        return refined_labels_dict
    
    def ensemble_refine(
        self,
        dataloader: torch.utils.data.DataLoader,
        policies: List[RefinementPolicy],
        method: str = 'soft_voting'
    ) -> Dict[int, int]:
        """
        Refine labels using ensemble of policies.
        
        Args:
            dataloader: Data loader
            policies: List of refinement policies
            method: Ensemble method
        
        Returns:
            Dictionary mapping sample indices to refined labels
        """
        # Collect predictions from all policies
        all_predictions = {}
        
        for policy in policies:
            predictions = self.refine_dataset(dataloader, policy)
            for idx, label in predictions.items():
                if idx not in all_predictions:
                    all_predictions[idx] = []
                all_predictions[idx].append(label)
        
        # Aggregate predictions
        refined_labels = {}
        for idx, labels in all_predictions.items():
            # Majority voting
            refined_labels[idx] = int(np.bincount(labels).argmax())
        
        return refined_labels