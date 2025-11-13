"""
MAP-Elites Archive for maintaining diverse elite solutions.
"""

import numpy as np
from typing import Optional, List, Tuple, Dict
import pickle
import json
from pathlib import Path

from ..weak_supervision.label_refiner import RefinementPolicy


class MAPElitesArchive:
    """
    MAP-Elites Archive that maintains a grid of elite solutions.
    Each cell in the grid corresponds to a region in the behavioral space.
    """
    
    def __init__(
        self,
        dims: List[int],
        bounds: List[Tuple[float, float]],
        descriptor_names: List[str]
    ):
        """
        Initialize MAP-Elites archive.
        
        Args:
            dims: Dimensions of the archive grid (e.g., [10, 10] for 2D)
            bounds: Bounds for each behavioral descriptor [(min, max), ...]
            descriptor_names: Names of behavioral descriptors
        """
        self.dims = dims
        self.bounds = bounds
        self.descriptor_names = descriptor_names
        self.n_dims = len(dims)
        
        # Initialize archive grid
        self.archive = np.empty(dims, dtype=object)
        self.fitness = np.full(dims, -np.inf)
        
        # Statistics
        self.num_elites = 0
        self.num_evaluations = 0
        self.history = []
    
    def get_cell_index(self, descriptors: np.ndarray) -> Tuple[int, ...]:
        """
        Convert behavioral descriptors to archive cell indices.
        
        Args:
            descriptors: Behavioral descriptor values
        
        Returns:
            Tuple of cell indices
        """
        indices = []
        for i, (desc, (min_val, max_val), dim) in enumerate(zip(descriptors, self.bounds, self.dims)):
            # Clip to bounds
            desc = np.clip(desc, min_val, max_val)
            
            # Map to grid cell
            cell_idx = int((desc - min_val) / (max_val - min_val) * (dim - 1))
            cell_idx = np.clip(cell_idx, 0, dim - 1)
            indices.append(cell_idx)
        
        return tuple(indices)
    
    def add(
        self,
        policy: RefinementPolicy,
        descriptors: np.ndarray,
        fitness: float
    ) -> bool:
        """
        Add a solution to the archive if it improves the cell.
        
        Args:
            policy: Refinement policy
            descriptors: Behavioral descriptors
            fitness: Fitness value
        
        Returns:
            True if solution was added, False otherwise
        """
        self.num_evaluations += 1
        
        # Get cell index
        cell_idx = self.get_cell_index(descriptors)
        
        # Check if this improves the cell
        if fitness > self.fitness[cell_idx]:
            # Store the elite
            self.archive[cell_idx] = policy.clone()
            self.fitness[cell_idx] = fitness
            
            # Update statistics
            if self.archive[cell_idx] is not None:
                if np.isinf(self.fitness[cell_idx]) and self.fitness[cell_idx] < 0:
                    self.num_elites += 1
            else:
                self.num_elites += 1
            
            # Record history
            self.history.append({
                'evaluation': self.num_evaluations,
                'fitness': fitness,
                'descriptors': descriptors.tolist(),
                'cell_idx': cell_idx
            })
            
            return True
        
        return False
    
    def get_random_elite(self) -> Optional[RefinementPolicy]:
        """
        Get a random elite from the archive.
        
        Returns:
            Random elite policy or None if archive is empty
        """
        if self.num_elites == 0:
            return None
        
        # Get indices of non-empty cells
        non_empty_indices = np.argwhere(~np.isinf(self.fitness))
        
        if len(non_empty_indices) == 0:
            return None
        
        # Select random cell
        random_idx = tuple(non_empty_indices[np.random.randint(len(non_empty_indices))])
        
        return self.archive[random_idx].clone()
    
    def get_top_k_elites(self, k: int = 5) -> List[Tuple[RefinementPolicy, float]]:
        """
        Get top k elites by fitness.
        
        Args:
            k: Number of elites to return
        
        Returns:
            List of (policy, fitness) tuples
        """
        # Get all non-empty cells
        non_empty_mask = ~np.isinf(self.fitness)
        indices = np.argwhere(non_empty_mask)
        
        if len(indices) == 0:
            return []
        
        # Get fitness values and sort
        fitness_values = self.fitness[non_empty_mask]
        sorted_indices = np.argsort(fitness_values)[::-1][:k]
        
        # Collect top k elites
        top_elites = []
        for idx in sorted_indices:
            cell_idx = tuple(indices[idx])
            policy = self.archive[cell_idx]
            fitness = self.fitness[cell_idx]
            top_elites.append((policy.clone(), fitness))
        
        return top_elites
    
    def get_all_elites(self) -> List[Tuple[RefinementPolicy, float, np.ndarray]]:
        """
        Get all elites in the archive.
        
        Returns:
            List of (policy, fitness, descriptors) tuples
        """
        elites = []
        
        for idx in np.ndindex(*self.dims):
            if not np.isinf(self.fitness[idx]):
                policy = self.archive[idx]
                fitness = self.fitness[idx]
                
                # Reconstruct descriptors from cell index
                descriptors = self._cell_to_descriptors(idx)
                
                elites.append((policy.clone(), fitness, descriptors))
        
        return elites
    
    def _cell_to_descriptors(self, cell_idx: Tuple[int, ...]) -> np.ndarray:
        """Convert cell index to descriptor values (cell center)."""
        descriptors = []
        for i, (idx, (min_val, max_val), dim) in enumerate(zip(cell_idx, self.bounds, self.dims)):
            # Get cell center
            desc_val = min_val + (idx + 0.5) * (max_val - min_val) / dim
            descriptors.append(desc_val)
        
        return np.array(descriptors)
    
    def get_coverage(self) -> float:
        """
        Get archive coverage (fraction of filled cells).
        
        Returns:
            Coverage percentage
        """
        return self.num_elites / np.prod(self.dims)
    
    def get_best_fitness(self) -> float:
        """Get best fitness in archive."""
        non_empty_fitness = self.fitness[~np.isinf(self.fitness)]
        if len(non_empty_fitness) == 0:
            return -np.inf
        return np.max(non_empty_fitness)
    
    def get_mean_fitness(self) -> float:
        """Get mean fitness of elites in archive."""
        non_empty_fitness = self.fitness[~np.isinf(self.fitness)]
        if len(non_empty_fitness) == 0:
            return -np.inf
        return np.mean(non_empty_fitness)
    
    def save(self, filepath: str):
        """Save archive to file."""
        filepath = Path(filepath)
        filepath.parent.mkdir(parents=True, exist_ok=True)
        
        data = {
            'dims': self.dims,
            'bounds': self.bounds,
            'descriptor_names': self.descriptor_names,
            'fitness': self.fitness,
            'num_elites': self.num_elites,
            'num_evaluations': self.num_evaluations,
            'history': self.history
        }
        
        # Save archive separately (pickle for objects)
        with open(str(filepath) + '.pkl', 'wb') as f:
            pickle.dump(self.archive, f)
        
        # Save metadata (JSON for readability)
        with open(str(filepath) + '.json', 'w') as f:
            json.dump(data, f, indent=2, default=lambda x: x.tolist() if isinstance(x, np.ndarray) else x)
    
    def load(self, filepath: str):
        """Load archive from file."""
        filepath = Path(filepath)
        
        # Load archive
        with open(str(filepath) + '.pkl', 'rb') as f:
            self.archive = pickle.load(f)
        
        # Load metadata
        with open(str(filepath) + '.json', 'r') as f:
            data = json.load(f)
        
        self.dims = data['dims']
        self.bounds = data['bounds']
        self.descriptor_names = data['descriptor_names']
        self.fitness = np.array(data['fitness'])
        self.num_elites = data['num_elites']
        self.num_evaluations = data['num_evaluations']
        self.history = data['history']
        self.n_dims = len(self.dims)
    
    def __repr__(self) -> str:
        return (f"MAPElitesArchive(dims={self.dims}, "
                f"num_elites={self.num_elites}, "
                f"coverage={self.get_coverage():.2%}, "
                f"best_fitness={self.get_best_fitness():.4f})")