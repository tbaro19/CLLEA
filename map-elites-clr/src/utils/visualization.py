"""
Visualization utilities for MAP-Elites archive and training results.
"""

import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from typing import Dict, List, Optional
from pathlib import Path
import torch

from ..map_elites.archive import MAPElitesArchive


def plot_elite_map(
    archive: MAPElitesArchive,
    save_path: Optional[str] = None,
    figsize: tuple = (12, 10),
    cmap: str = 'viridis'
):
    """
    Plot the MAP-Elites archive as a heatmap.
    
    Args:
        archive: MAP-Elites archive
        save_path: Path to save figure
        figsize: Figure size
        cmap: Colormap
    """
    if archive.n_dims != 2:
        print(f"Warning: Can only visualize 2D archives, got {archive.n_dims}D")
        return
    
    fig, ax = plt.subplots(figsize=figsize)
    
    # Create heatmap
    fitness_grid = archive.fitness.copy()
    fitness_grid[np.isinf(fitness_grid)] = np.nan
    
    im = ax.imshow(
        fitness_grid.T,
        origin='lower',
        aspect='auto',
        cmap=cmap,
        interpolation='nearest'
    )
    
    # Add colorbar
    cbar = plt.colorbar(im, ax=ax)
    cbar.set_label('Fitness', rotation=270, labelpad=20, fontsize=12)
    
    # Labels
    ax.set_xlabel(f'{archive.descriptor_names[0]}', fontsize=14)
    ax.set_ylabel(f'{archive.descriptor_names[1]}', fontsize=14)
    ax.set_title(f'MAP-Elites Archive (Coverage: {archive.get_coverage():.1%}, '
                 f'Best: {archive.get_best_fitness():.4f})',
                 fontsize=16)
    
    # Add grid
    ax.grid(False)
    
    plt.tight_layout()
    
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved elite map to {save_path}")
    
    plt.close()


def plot_fitness_evolution(
    archive: MAPElitesArchive,
    save_path: Optional[str] = None,
    figsize: tuple = (12, 6)
):
    """
    Plot fitness evolution over evaluations.
    
    Args:
        archive: MAP-Elites archive
        save_path: Path to save figure
        figsize: Figure size
    """
    if not archive.history:
        print("No history data available")
        return
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize)
    
    # Extract data
    evaluations = [h['evaluation'] for h in archive.history]
    fitness_values = [h['fitness'] for h in archive.history]
    
    # Compute running best
    running_best = np.maximum.accumulate(fitness_values)
    
    # Plot fitness over time
    ax1.scatter(evaluations, fitness_values, alpha=0.3, s=10, label='Evaluations')
    ax1.plot(evaluations, running_best, 'r-', linewidth=2, label='Best')
    ax1.set_xlabel('Evaluation', fontsize=12)
    ax1.set_ylabel('Fitness', fontsize=12)
    ax1.set_title('Fitness Evolution', fontsize=14)
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Plot coverage over time
    coverage_points = []
    for i in range(0, len(evaluations), max(1, len(evaluations) // 100)):
        # Count unique cells up to this point
        unique_cells = len(set([tuple(h['cell_idx']) for h in archive.history[:i+1]]))
        total_cells = np.prod(archive.dims)
        coverage_points.append((evaluations[i], unique_cells / total_cells))
    
    if coverage_points:
        evals, covs = zip(*coverage_points)
        ax2.plot(evals, covs, 'b-', linewidth=2)
        ax2.set_xlabel('Evaluation', fontsize=12)
        ax2.set_ylabel('Coverage', fontsize=12)
        ax2.set_title('Archive Coverage', fontsize=14)
        ax2.grid(True, alpha=0.3)
        ax2.set_ylim([0, 1])
    
    plt.tight_layout()
    
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved fitness evolution to {save_path}")
    
    plt.close()


def plot_training_curves(
    train_metrics: Dict[str, List[float]],
    val_metrics: Dict[str, List[float]],
    save_path: Optional[str] = None,
    figsize: tuple = (14, 5)
):
    """
    Plot training and validation metrics.
    
    Args:
        train_metrics: Training metrics
        val_metrics: Validation metrics
        save_path: Path to save figure
        figsize: Figure size
    """
    fig, axes = plt.subplots(1, 2, figsize=figsize)
    
    epochs = range(1, len(train_metrics.get('loss', [])) + 1)
    
    # Loss plot
    if 'loss' in train_metrics and 'loss' in val_metrics:
        axes[0].plot(epochs, train_metrics['loss'], 'b-', label='Train', linewidth=2)
        axes[0].plot(epochs, val_metrics['loss'], 'r-', label='Validation', linewidth=2)
        axes[0].set_xlabel('Epoch', fontsize=12)
        axes[0].set_ylabel('Loss', fontsize=12)
        axes[0].set_title('Training Loss', fontsize=14)
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)
    
    # Accuracy plot
    if 'accuracy' in train_metrics and 'accuracy' in val_metrics:
        axes[1].plot(epochs, train_metrics['accuracy'], 'b-', label='Train', linewidth=2)
        axes[1].plot(epochs, val_metrics['accuracy'], 'r-', label='Validation', linewidth=2)
        axes[1].set_xlabel('Epoch', fontsize=12)
        axes[1].set_ylabel('Accuracy', fontsize=12)
        axes[1].set_title('Training Accuracy', fontsize=14)
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved training curves to {save_path}")
    
    plt.close()


def plot_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: Optional[List[str]] = None,
    save_path: Optional[str] = None,
    figsize: tuple = (10, 8)
):
    """
    Plot confusion matrix.
    
    Args:
        y_true: True labels
        y_pred: Predicted labels
        class_names: Class names
        save_path: Path to save figure
        figsize: Figure size
    """
    from sklearn.metrics import confusion_matrix
    
    cm = confusion_matrix(y_true, y_pred)
    
    plt.figure(figsize=figsize)
    sns.heatmap(
        cm,
        annot=True,
        fmt='d',
        cmap='Blues',
        xticklabels=class_names or range(cm.shape[1]),
        yticklabels=class_names or range(cm.shape[0])
    )
    plt.xlabel('Predicted', fontsize=12)
    plt.ylabel('True', fontsize=12)
    plt.title('Confusion Matrix', fontsize=14)
    plt.tight_layout()
    
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved confusion matrix to {save_path}")
    
    plt.close()


def plot_label_quality(
    refined_labels: Dict[int, int],
    true_labels: Dict[int, int],
    save_path: Optional[str] = None,
    figsize: tuple = (10, 6)
):
    """
    Plot label refinement quality statistics.
    
    Args:
        refined_labels: Refined pseudo-labels
        true_labels: True labels
        save_path: Path to save figure
        figsize: Figure size
    """
    # Compute agreement
    common_indices = set(refined_labels.keys()) & set(true_labels.keys())
    agreements = [refined_labels[idx] == true_labels[idx] for idx in common_indices]
    accuracy = np.mean(agreements) if agreements else 0.0
    
    fig, ax = plt.subplots(figsize=figsize)
    
    # Bar plot
    categories = ['Correct', 'Incorrect']
    counts = [sum(agreements), len(agreements) - sum(agreements)]
    colors = ['green', 'red']
    
    ax.bar(categories, counts, color=colors, alpha=0.7)
    ax.set_ylabel('Count', fontsize=12)
    ax.set_title(f'Label Refinement Quality (Accuracy: {accuracy:.2%})', fontsize=14)
    
    # Add count labels
    for i, count in enumerate(counts):
        ax.text(i, count + max(counts) * 0.02, str(count), 
                ha='center', va='bottom', fontsize=12, fontweight='bold')
    
    plt.tight_layout()
    
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved label quality plot to {save_path}")
    
    plt.close()


def visualize_all_results(
    archive: MAPElitesArchive,
    train_metrics: Dict,
    val_metrics: Dict,
    output_dir: str
):
    """
    Generate all visualization plots.
    
    Args:
        archive: MAP-Elites archive
        train_metrics: Training metrics
        val_metrics: Validation metrics
        output_dir: Output directory for plots
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print("Generating visualizations...")
    
    # Elite map
    plot_elite_map(archive, save_path=str(output_dir / "elite_map.png"))
    
    # Fitness evolution
    plot_fitness_evolution(archive, save_path=str(output_dir / "fitness_evolution.png"))
    
    # Training curves
    if train_metrics and val_metrics:
        plot_training_curves(
            train_metrics,
            val_metrics,
            save_path=str(output_dir / "training_curves.png")
        )
    
    print(f"Visualizations saved to {output_dir}")