"""
Main training script for MAP-Elites-Driven Complementary Label Refinement.
"""

import os
import sys
import argparse
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import random
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.utils.config import Config, get_default_config, create_experiment_dirs
from src.data.climage_loader import create_climage_dataloaders
from src.data.preprocessor import get_train_transforms, get_val_transforms
from src.models.neural_network import create_model
from src.models.clr_model import create_clr_model
from src.map_elites.evolution import run_map_elites
from src.weak_supervision.label_refiner import LabelRefiner
from src.utils.visualization import visualize_all_results


def set_seed(seed: int):
    """Set random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def train_model(
    model: nn.Module,
    train_loader: torch.utils.data.DataLoader,
    val_loader: torch.utils.data.DataLoader,
    optimizer: optim.Optimizer,
    criterion: nn.Module,
    num_epochs: int,
    device: str,
    refined_labels: dict = None
) -> tuple:
    """
    Train model with refined labels.
    
    Args:
        model: Model to train
        train_loader: Training data loader
        val_loader: Validation data loader
        optimizer: Optimizer
        criterion: Loss criterion
        num_epochs: Number of epochs
        device: Device to use
        refined_labels: Dictionary of refined labels (optional)
    
    Returns:
        Training and validation metrics
    """
    train_metrics = {'loss': [], 'accuracy': []}
    val_metrics = {'loss': [], 'accuracy': []}
    
    best_val_acc = 0.0
    
    for epoch in range(num_epochs):
        # Training phase
        model.train()
        train_loss = 0.0
        train_correct = 0
        train_total = 0
        
        for batch in train_loader:
            images = batch['image'].to(device)
            
            # Use refined labels if available, otherwise use complementary labels
            if refined_labels is not None:
                labels = torch.tensor(
                    [refined_labels.get(idx.item(), 0) for idx in batch['index']],
                    dtype=torch.long
                ).to(device)
            else:
                labels = batch['complementary_label'].to(device)
            
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
            _, predicted = outputs.max(1)
            train_total += labels.size(0)
            train_correct += predicted.eq(labels).sum().item()
        
        train_acc = train_correct / train_total
        train_metrics['loss'].append(train_loss / len(train_loader))
        train_metrics['accuracy'].append(train_acc)
        
        # Validation phase
        model.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0
        
        with torch.no_grad():
            for batch in val_loader:
                images = batch['image'].to(device)
                labels = batch['true_label'].to(device)
                
                outputs = model(images)
                loss = criterion(outputs, labels)
                
                val_loss += loss.item()
                _, predicted = outputs.max(1)
                val_total += labels.size(0)
                val_correct += predicted.eq(labels).sum().item()
        
        val_acc = val_correct / val_total
        val_metrics['loss'].append(val_loss / len(val_loader))
        val_metrics['accuracy'].append(val_acc)
        
        print(f'Epoch {epoch+1}/{num_epochs}:')
        print(f'  Train Loss: {train_metrics["loss"][-1]:.4f}, Train Acc: {train_acc:.4f}')
        print(f'  Val Loss: {val_metrics["loss"][-1]:.4f}, Val Acc: {val_acc:.4f}')
        
        if val_acc > best_val_acc:
            best_val_acc = val_acc
    
    return train_metrics, val_metrics


def main(config: Config):
    """Main training function."""
    
    # Setup
    print("="*80)
    print("MAP-Elites-Driven Complementary Label Refinement")
    print("="*80)
    
    # Set seed
    set_seed(config.training.seed)
    
    # Create experiment directories
    create_experiment_dirs(config)
    
    # Device setup
    device = config.training.device if torch.cuda.is_available() else 'cpu'
    print(f"\nUsing device: {device}")
    
    # Data loading
    print(f"\nLoading CLImage dataset: {config.data.dataset_name}...")
    train_transforms = get_train_transforms(
        image_size=config.data.image_size,
        augmentation=config.data.augmentation
    )
    val_transforms = get_val_transforms(image_size=config.data.image_size)
    
    train_loader, val_loader, test_loader = create_climage_dataloaders(
        dataset_name=config.data.dataset_name,
        data_dir=config.data.data_dir,
        batch_size=config.data.batch_size,
        num_workers=config.data.num_workers,
        train_transform=train_transforms,
        val_transform=val_transforms,
        test_transform=val_transforms,
        download=False,  # Don't auto-download during training
        val_split=config.data.val_split
    )
    
    print(f"Train batches: {len(train_loader)}")
    print(f"Val batches: {len(val_loader)}")
    print(f"Test batches: {len(test_loader)}")
    
    # Model creation
    print(f"\nCreating {config.model.model_name} model...")
    base_model = create_model(
        model_name=config.model.model_name,
        num_classes=config.data.num_classes,
        pretrained=config.model.pretrained,
        dropout_rate=config.model.dropout_rate
    )
    
    model = create_clr_model(
        base_model=base_model,
        num_classes=config.data.num_classes,
        loss_type='complementary'
    ).to(device)
    
    # Optimizer and criterion
    optimizer = optim.Adam(
        model.parameters(),
        lr=config.model.learning_rate,
        weight_decay=config.model.weight_decay
    )
    
    criterion = nn.CrossEntropyLoss()
    
    # Baseline training (with original complementary labels)
    print("\n" + "="*80)
    print("Phase 1: Baseline Training with Complementary Labels")
    print("="*80)
    
    baseline_metrics = train_model(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        optimizer=optimizer,
        criterion=criterion,
        num_epochs=10,  # Quick baseline
        device=device,
        refined_labels=None
    )
    
    print(f"\nBaseline validation accuracy: {baseline_metrics[1]['accuracy'][-1]:.4f}")
    
    # MAP-Elites label refinement
    print("\n" + "="*80)
    print("Phase 2: MAP-Elites Label Refinement")
    print("="*80)
    
    archive = run_map_elites(
        config=config.map_elites,
        model=model,
        num_classes=config.data.num_classes,
        train_loader=train_loader,
        val_loader=val_loader,
        optimizer=optimizer,
        criterion=criterion,
        device=device,
        verbose=True
    )
    
    # Get elite ensemble
    print("\n" + "="*80)
    print("Phase 3: Final Training with Refined Labels")
    print("="*80)
    
    from src.map_elites.evolution import MAPElitesEvolution
    evolution = MAPElitesEvolution(config.map_elites, model, config.data.num_classes, device)
    elite_policies = evolution.get_elite_ensemble()
    
    print(f"Selected {len(elite_policies)} elite policies for ensemble")
    
    # Refine labels using ensemble
    label_refiner = LabelRefiner(model, config.data.num_classes, device)
    refined_labels = label_refiner.ensemble_refine(
        train_loader,
        elite_policies,
        method=config.map_elites.ensemble_method
    )
    
    print(f"Refined {len(refined_labels)} labels")
    
    # Final training with refined labels
    final_model = create_model(
        model_name=config.model.model_name,
        num_classes=config.data.num_classes,
        pretrained=config.model.pretrained,
        dropout_rate=config.model.dropout_rate
    ).to(device)
    
    final_optimizer = optim.Adam(
        final_model.parameters(),
        lr=config.model.learning_rate,
        weight_decay=config.model.weight_decay
    )
    
    final_train_metrics, final_val_metrics = train_model(
        model=final_model,
        train_loader=train_loader,
        val_loader=val_loader,
        optimizer=final_optimizer,
        criterion=criterion,
        num_epochs=config.training.num_epochs,
        device=device,
        refined_labels=refined_labels
    )
    
    # Results
    print("\n" + "="*80)
    print("Results Summary")
    print("="*80)
    print(f"Baseline Val Accuracy: {baseline_metrics[1]['accuracy'][-1]:.4f}")
    print(f"Final Val Accuracy: {final_val_metrics['accuracy'][-1]:.4f}")
    print(f"Improvement: {(final_val_metrics['accuracy'][-1] - baseline_metrics[1]['accuracy'][-1]):.4f}")
    print(f"Archive Coverage: {archive.get_coverage():.2%}")
    print(f"Best Archive Fitness: {archive.get_best_fitness():.4f}")
    
    # Visualizations
    print("\nGenerating visualizations...")
    viz_dir = Path(config.experiment.output_dir) / "visualizations"
    visualize_all_results(
        archive=archive,
        train_metrics=final_train_metrics,
        val_metrics=final_val_metrics,
        output_dir=str(viz_dir)
    )
    
    # Save models and archive
    print("\nSaving results...")
    checkpoint_dir = Path(config.experiment.checkpoint_dir)
    torch.save(final_model.state_dict(), checkpoint_dir / "final_model.pth")
    archive.save(str(checkpoint_dir / "archive"))
    
    print("\nTraining complete!")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="MAP-Elites CLL Training")
    parser.add_argument('--config', type=str, help='Path to config YAML file')
    parser.add_argument('--data_dir', type=str, default='data/climage', help='Data directory')
    parser.add_argument('--num_epochs', type=int, default=50, help='Number of training epochs')
    parser.add_argument('--batch_size', type=int, default=32, help='Batch size')
    parser.add_argument('--device', type=str, default='cuda', help='Device (cuda/cpu)')
    
    args = parser.parse_args()
    
    # Load configuration
    if args.config:
        config = Config.from_yaml(args.config)
    else:
        config = get_default_config()
    
    # Override with CLI args if provided
    if args.data_dir:
        config.data.data_dir = args.data_dir
    if args.num_epochs:
        config.training.num_epochs = args.num_epochs
    if args.batch_size:
        config.data.batch_size = args.batch_size
    if args.device:
        config.training.device = args.device
    
    # Run main
    try:
        main(config)
    except KeyboardInterrupt:
        print("\n\nTraining interrupted by user")
    except Exception as e:
        print(f"\n\nError during training: {e}")
        import traceback
        traceback.print_exc()