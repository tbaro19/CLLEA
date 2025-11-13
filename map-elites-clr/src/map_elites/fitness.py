"""
Fitness evaluation and behavior descriptor computation for MAP-Elites.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Dict, Tuple, List
from sklearn.metrics import accuracy_score, f1_score
from tqdm import tqdm

from ..weak_supervision.label_refiner import RefinementPolicy, LabelRefiner
from ..weak_supervision.complementary_labels import compute_label_entropy, compute_label_consistency


class FitnessEvaluator:
    """
    Evaluates fitness and computes behavioral descriptors for refinement policies.
    """
    
    def __init__(
        self,
        model: nn.Module,
        num_classes: int,
        device: str = 'cuda',
        evaluation_epochs: int = 3
    ):
        """
        Initialize fitness evaluator.
        
        Args:
            model: Base model for evaluation
            num_classes: Number of classes
            device: Device to use
            evaluation_epochs: Number of epochs for evaluation
        """
        self.model = model
        self.num_classes = num_classes
        self.device = device
        self.evaluation_epochs = evaluation_epochs
        self.label_refiner = LabelRefiner(model, num_classes, device)
    
    def evaluate(
        self,
        policy: RefinementPolicy,
        train_loader: torch.utils.data.DataLoader,
        val_loader: torch.utils.data.DataLoader,
        optimizer: torch.optim.Optimizer,
        criterion: nn.Module
    ) -> Tuple[float, Dict]:
        """
        Evaluate a refinement policy.
        
        Args:
            policy: Refinement policy to evaluate
            train_loader: Training data loader
            val_loader: Validation data loader
            optimizer: Optimizer for training
            criterion: Loss criterion
        
        Returns:
            Fitness value and behavioral descriptors
        """
        # Clone model for evaluation
        eval_model = self._clone_model()
        eval_optimizer = torch.optim.Adam(eval_model.parameters(), lr=optimizer.defaults['lr'])
        
        # Refine labels using policy
        refined_labels = self.label_refiner.refine_dataset(train_loader, policy)
        
        # Train model with refined labels for a few epochs
        train_metrics = self._train_with_refined_labels(
            eval_model,
            eval_optimizer,
            criterion,
            train_loader,
            refined_labels,
            epochs=self.evaluation_epochs
        )
        
        # Evaluate on validation set
        val_metrics = self._evaluate_model(eval_model, val_loader)
        
        # Compute fitness (validation accuracy)
        fitness = val_metrics['accuracy']
        
        # Compute behavioral descriptors
        descriptors = self._compute_descriptors(
            eval_model,
            train_loader,
            refined_labels,
            policy
        )
        
        # Update policy descriptors
        policy.entropy = descriptors['entropy']
        policy.consistency = descriptors['consistency']
        policy.confidence = descriptors['confidence']
        policy.fitness = fitness
        
        return fitness, descriptors
    
    def _clone_model(self) -> nn.Module:
        """Create a fresh copy of the model."""
        # Simple approach: reinitialize the model
        model_class = self.model.__class__
        if hasattr(self.model, 'base_model'):
            # For CLR models
            from ..models.clr_model import create_clr_model
            from ..models.neural_network import create_model
            
            base_model = create_model(
                model_name='resnet18',
                num_classes=self.num_classes,
                pretrained=False
            )
            new_model = create_clr_model(base_model, self.num_classes)
        else:
            # For base models
            from ..models.neural_network import create_model
            new_model = create_model(
                model_name='resnet18',
                num_classes=self.num_classes,
                pretrained=False
            )
        
        return new_model.to(self.device)
    
    def _train_with_refined_labels(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        criterion: nn.Module,
        train_loader: torch.utils.data.DataLoader,
        refined_labels: Dict[int, int],
        epochs: int = 3
    ) -> Dict:
        """Train model with refined labels."""
        model.train()
        
        for epoch in range(epochs):
            total_loss = 0.0
            correct = 0
            total = 0
            
            for batch in train_loader:
                images = batch['image'].to(self.device)
                indices = batch['index']
                
                # Get refined labels for this batch
                batch_labels = torch.tensor(
                    [refined_labels.get(idx.item(), 0) for idx in indices],
                    dtype=torch.long
                ).to(self.device)
                
                # Forward pass
                optimizer.zero_grad()
                outputs = model(images)
                loss = F.cross_entropy(outputs, batch_labels)
                
                # Backward pass
                loss.backward()
                optimizer.step()
                
                # Statistics
                total_loss += loss.item()
                _, predicted = outputs.max(1)
                total += batch_labels.size(0)
                correct += predicted.eq(batch_labels).sum().item()
        
        return {
            'loss': total_loss / len(train_loader),
            'accuracy': correct / total
        }
    
    def _evaluate_model(
        self,
        model: nn.Module,
        val_loader: torch.utils.data.DataLoader
    ) -> Dict:
        """Evaluate model on validation set."""
        model.eval()
        
        all_preds = []
        all_labels = []
        total_loss = 0.0
        
        with torch.no_grad():
            for batch in val_loader:
                images = batch['image'].to(self.device)
                labels = batch['true_label'].to(self.device)
                
                outputs = model(images)
                loss = F.cross_entropy(outputs, labels)
                
                _, predicted = outputs.max(1)
                
                all_preds.extend(predicted.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
                total_loss += loss.item()
        
        accuracy = accuracy_score(all_labels, all_preds)
        f1 = f1_score(all_labels, all_preds, average='macro')
        
        return {
            'accuracy': accuracy,
            'f1_score': f1,
            'loss': total_loss / len(val_loader)
        }
    
    def _compute_descriptors(
        self,
        model: nn.Module,
        train_loader: torch.utils.data.DataLoader,
        refined_labels: Dict[int, int],
        policy: RefinementPolicy
    ) -> Dict:
        """Compute behavioral descriptors."""
        model.eval()
        
        all_entropy = []
        all_confidence = []
        all_features = []
        all_refined_labels = []
        
        with torch.no_grad():
            for batch in train_loader:
                images = batch['image'].to(self.device)
                indices = batch['index']
                
                # Get model outputs
                if hasattr(model, 'forward'):
                    outputs, features = model(images, return_features=True)
                else:
                    outputs = model(images)
                    features = outputs
                
                # Compute entropy
                entropy = compute_label_entropy(outputs)
                all_entropy.extend(entropy.cpu().numpy())
                
                # Compute confidence
                probs = F.softmax(outputs, dim=1)
                confidence, _ = probs.max(dim=1)
                all_confidence.extend(confidence.cpu().numpy())
                
                # Collect features and labels
                all_features.append(features.cpu())
                batch_labels = [refined_labels.get(idx.item(), 0) for idx in indices]
                all_refined_labels.extend(batch_labels)
        
        # Compute consistency (simplified version)
        all_features = torch.cat(all_features, dim=0)
        all_refined_labels = torch.tensor(all_refined_labels)
        
        # Sample for efficiency
        if len(all_features) > 1000:
            sample_idx = np.random.choice(len(all_features), 1000, replace=False)
            sample_features = all_features[sample_idx]
            sample_labels = all_refined_labels[sample_idx]
            consistency = compute_label_consistency(sample_features, sample_labels, k=10)
            avg_consistency = consistency.mean().item()
        else:
            consistency = compute_label_consistency(all_features, all_refined_labels, k=10)
            avg_consistency = consistency.mean().item()
        
        return {
            'entropy': np.mean(all_entropy),
            'consistency': avg_consistency,
            'confidence': np.mean(all_confidence)
        }


def compute_behavioral_descriptors(
    policy: RefinementPolicy,
    model: nn.Module,
    dataloader: torch.utils.data.DataLoader,
    device: str = 'cuda'
) -> np.ndarray:
    """
    Compute behavioral descriptors for a policy.
    
    Args:
        policy: Refinement policy
        model: Model for evaluation
        dataloader: Data loader
        device: Device to use
    
    Returns:
        Array of descriptor values
    """
    # Use cached descriptors if available
    if policy.entropy > 0 and policy.consistency > 0:
        return np.array([policy.entropy, policy.consistency])
    
    # Otherwise compute them
    evaluator = FitnessEvaluator(model, policy.num_classes, device)
    label_refiner = LabelRefiner(model, policy.num_classes, device)
    
    refined_labels = label_refiner.refine_dataset(dataloader, policy)
    descriptors = evaluator._compute_descriptors(model, dataloader, refined_labels, policy)
    
    return np.array([descriptors['entropy'], descriptors['consistency']])