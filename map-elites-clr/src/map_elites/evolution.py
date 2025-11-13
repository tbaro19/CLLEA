"""
MAP-Elites evolutionary operators and main loop.
"""

import numpy as np
import torch
from typing import List, Tuple, Optional
from tqdm import tqdm
import copy

from .archive import MAPElitesArchive
from .fitness import FitnessEvaluator, compute_behavioral_descriptors
from ..weak_supervision.label_refiner import RefinementPolicy
from ..utils.config import MAPElitesConfig


class MAPElitesEvolution:
    """
    MAP-Elites evolutionary algorithm for label refinement.
    """
    
    def __init__(
        self,
        config: MAPElitesConfig,
        model: torch.nn.Module,
        num_classes: int,
        device: str = 'cuda'
    ):
        """
        Initialize MAP-Elites evolution.
        
        Args:
            config: MAP-Elites configuration
            model: Base model
            num_classes: Number of classes
            device: Device to use
        """
        self.config = config
        self.model = model
        self.num_classes = num_classes
        self.device = device
        
        # Initialize archive
        descriptor_bounds = self._get_descriptor_bounds()
        self.archive = MAPElitesArchive(
            dims=config.archive_dims,
            bounds=descriptor_bounds,
            descriptor_names=config.behavior_descriptors
        )
        
        # Initialize fitness evaluator
        self.evaluator = FitnessEvaluator(
            model=model,
            num_classes=num_classes,
            device=device,
            evaluation_epochs=config.evaluation_epochs
        )
    
    def _get_descriptor_bounds(self) -> List[Tuple[float, float]]:
        """Get bounds for behavioral descriptors."""
        bounds = []
        for desc in self.config.behavior_descriptors:
            if desc == "entropy":
                bounds.append(self.config.entropy_bounds)
            elif desc == "consistency":
                bounds.append(self.config.consistency_bounds)
            elif desc == "confidence":
                bounds.append(self.config.confidence_bounds)
            else:
                raise ValueError(f"Unknown descriptor: {desc}")
        return bounds
    
    def initialize_population(self) -> List[RefinementPolicy]:
        """
        Initialize random population of policies.
        
        Returns:
            List of initial policies
        """
        population = []
        for _ in range(self.config.initial_population):
            policy = RefinementPolicy(
                confidence_threshold=np.random.uniform(0.5, 0.95),
                temperature=np.random.uniform(0.5, 2.0),
                neighbor_k=np.random.randint(5, 50),
                mixup_alpha=np.random.uniform(0.0, 1.0),
                label_smoothing=np.random.uniform(0.0, 0.3),
                consistency_weight=np.random.uniform(0.0, 1.0),
                policy_type=np.random.choice(["confidence", "neighbor", "hybrid"])
            )
            population.append(policy)
        
        return population
    
    def mutate(self, policy: RefinementPolicy) -> RefinementPolicy:
        """
        Mutate a policy.
        
        Args:
            policy: Policy to mutate
        
        Returns:
            Mutated policy
        """
        new_policy = policy.clone()
        new_policy.mutate(
            mutation_rate=self.config.mutation_rate,
            mutation_strength=self.config.mutation_strength
        )
        return new_policy
    
    def run(
        self,
        train_loader: torch.utils.data.DataLoader,
        val_loader: torch.utils.data.DataLoader,
        optimizer: torch.optim.Optimizer,
        criterion: torch.nn.Module,
        verbose: bool = True
    ) -> MAPElitesArchive:
        """
        Run MAP-Elites evolution.
        
        Args:
            train_loader: Training data loader
            val_loader: Validation data loader
            optimizer: Optimizer
            criterion: Loss criterion
            verbose: Whether to show progress
        
        Returns:
            Filled archive
        """
        # Initialize population
        if verbose:
            print("Initializing population...")
        
        initial_population = self.initialize_population()
        
        # Evaluate initial population
        if verbose:
            print("Evaluating initial population...")
            iterator = tqdm(initial_population, desc="Initial evaluation")
        else:
            iterator = initial_population
        
        for policy in iterator:
            fitness, descriptors = self.evaluator.evaluate(
                policy, train_loader, val_loader, optimizer, criterion
            )
            
            desc_values = np.array([
                descriptors.get(name, 0.0) for name in self.config.behavior_descriptors
            ])
            
            self.archive.add(policy, desc_values, fitness)
        
        # Main MAP-Elites loop
        if verbose:
            print(f"\nRunning MAP-Elites for {self.config.num_iterations} iterations...")
            iterator = tqdm(range(self.config.num_iterations), desc="Evolution")
        else:
            iterator = range(self.config.num_iterations)
        
        for iteration in iterator:
            # Select random elite
            elite = self.archive.get_random_elite()
            
            if elite is None:
                # If archive is empty, create random policy
                elite = RefinementPolicy()
            
            # Mutate
            new_policy = self.mutate(elite)
            
            # Evaluate
            fitness, descriptors = self.evaluator.evaluate(
                new_policy, train_loader, val_loader, optimizer, criterion
            )
            
            desc_values = np.array([
                descriptors.get(name, 0.0) for name in self.config.behavior_descriptors
            ])
            
            # Add to archive
            added = self.archive.add(new_policy, desc_values, fitness)
            
            # Update progress bar
            if verbose and hasattr(iterator, 'set_postfix'):
                iterator.set_postfix({
                    'elites': self.archive.num_elites,
                    'coverage': f'{self.archive.get_coverage():.2%}',
                    'best_fit': f'{self.archive.get_best_fitness():.4f}',
                    'added': added
                })
        
        if verbose:
            print(f"\nEvolution complete!")
            print(f"Final archive: {self.archive}")
            print(f"Best fitness: {self.archive.get_best_fitness():.4f}")
            print(f"Mean fitness: {self.archive.get_mean_fitness():.4f}")
        
        return self.archive
    
    def get_elite_ensemble(self, k: Optional[int] = None) -> List[RefinementPolicy]:
        """
        Get top k elites for ensemble.
        
        Args:
            k: Number of elites (default: from config)
        
        Returns:
            List of elite policies
        """
        if k is None:
            k = self.config.elite_selection_k
        
        top_elites = self.archive.get_top_k_elites(k)
        return [policy for policy, _ in top_elites]


def run_map_elites(
    config: MAPElitesConfig,
    model: torch.nn.Module,
    num_classes: int,
    train_loader: torch.utils.data.DataLoader,
    val_loader: torch.utils.data.DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: torch.nn.Module,
    device: str = 'cuda',
    verbose: bool = True
) -> MAPElitesArchive:
    """
    Convenience function to run MAP-Elites.
    
    Args:
        config: MAP-Elites configuration
        model: Base model
        num_classes: Number of classes
        train_loader: Training data loader
        val_loader: Validation data loader
        optimizer: Optimizer
        criterion: Loss criterion
        device: Device to use
        verbose: Whether to show progress
    
    Returns:
        Filled archive
    """
    evolution = MAPElitesEvolution(config, model, num_classes, device)
    archive = evolution.run(train_loader, val_loader, optimizer, criterion, verbose)
    return archive