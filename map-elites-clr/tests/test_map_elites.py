"""
Unit tests for MAP-Elites components.
"""

import unittest
import numpy as np
import torch
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.map_elites.archive import MAPElitesArchive
from src.weak_supervision.label_refiner import RefinementPolicy


class TestMAPElitesArchive(unittest.TestCase):
    """Test MAP-Elites archive functionality."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.dims = [5, 5]
        self.bounds = [(0.0, 1.0), (0.0, 1.0)]
        self.descriptor_names = ["entropy", "consistency"]
        self.archive = MAPElitesArchive(
            dims=self.dims,
            bounds=self.bounds,
            descriptor_names=self.descriptor_names
        )
    
    def test_archive_initialization(self):
        """Test archive is properly initialized."""
        self.assertEqual(self.archive.dims, self.dims)
        self.assertEqual(self.archive.bounds, self.bounds)
        self.assertEqual(self.archive.n_dims, 2)
        self.assertEqual(self.archive.num_elites, 0)
    
    def test_get_cell_index(self):
        """Test cell index computation."""
        descriptors = np.array([0.5, 0.5])
        cell_idx = self.archive.get_cell_index(descriptors)
        self.assertIsInstance(cell_idx, tuple)
        self.assertEqual(len(cell_idx), 2)
        self.assertTrue(all(0 <= idx < dim for idx, dim in zip(cell_idx, self.dims)))
    
    def test_add_solution(self):
        """Test adding solutions to archive."""
        policy = RefinementPolicy()
        descriptors = np.array([0.5, 0.5])
        fitness = 0.8
        
        added = self.archive.add(policy, descriptors, fitness)
        self.assertTrue(added)
        self.assertEqual(self.archive.num_elites, 1)
    
    def test_add_better_solution(self):
        """Test that better solutions replace worse ones."""
        policy1 = RefinementPolicy()
        policy2 = RefinementPolicy()
        descriptors = np.array([0.5, 0.5])
        
        self.archive.add(policy1, descriptors, fitness=0.6)
        self.archive.add(policy2, descriptors, fitness=0.8)
        
        cell_idx = self.archive.get_cell_index(descriptors)
        self.assertEqual(self.archive.fitness[cell_idx], 0.8)
    
    def test_get_random_elite(self):
        """Test random elite selection."""
        # Empty archive
        self.assertIsNone(self.archive.get_random_elite())
        
        # Add some elites
        for i in range(5):
            policy = RefinementPolicy()
            descriptors = np.array([i * 0.2, i * 0.2])
            self.archive.add(policy, descriptors, fitness=0.5 + i * 0.1)
        
        elite = self.archive.get_random_elite()
        self.assertIsNotNone(elite)
        self.assertIsInstance(elite, RefinementPolicy)
    
    def test_get_top_k_elites(self):
        """Test top-k elite selection."""
        # Add elites with different fitness
        for i in range(10):
            policy = RefinementPolicy()
            descriptors = np.array([np.random.rand(), np.random.rand()])
            self.archive.add(policy, descriptors, fitness=i * 0.1)
        
        top_elites = self.archive.get_top_k_elites(k=3)
        self.assertEqual(len(top_elites), 3)
        
        # Check that they're sorted by fitness
        fitness_values = [fitness for _, fitness in top_elites]
        self.assertEqual(fitness_values, sorted(fitness_values, reverse=True))
    
    def test_coverage(self):
        """Test coverage computation."""
        self.assertEqual(self.archive.get_coverage(), 0.0)
        
        # Fill some cells
        for i in range(5):
            policy = RefinementPolicy()
            descriptors = np.array([i * 0.2, 0.5])
            self.archive.add(policy, descriptors, fitness=0.5)
        
        coverage = self.archive.get_coverage()
        self.assertGreater(coverage, 0.0)
        self.assertLessEqual(coverage, 1.0)


class TestRefinementPolicy(unittest.TestCase):
    """Test refinement policy functionality."""
    
    def test_policy_initialization(self):
        """Test policy initialization."""
        policy = RefinementPolicy()
        self.assertIsNotNone(policy)
        self.assertGreater(policy.confidence_threshold, 0.0)
        self.assertLess(policy.confidence_threshold, 1.0)
    
    def test_policy_clone(self):
        """Test policy cloning."""
        policy1 = RefinementPolicy(confidence_threshold=0.75)
        policy2 = policy1.clone()
        
        self.assertEqual(policy1.confidence_threshold, policy2.confidence_threshold)
        
        # Modify clone
        policy2.confidence_threshold = 0.85
        self.assertNotEqual(policy1.confidence_threshold, policy2.confidence_threshold)
    
    def test_policy_mutation(self):
        """Test policy mutation."""
        policy = RefinementPolicy(confidence_threshold=0.7)
        original_threshold = policy.confidence_threshold
        
        policy.mutate(mutation_rate=1.0, mutation_strength=0.3)
        
        # Should have changed (with very high probability)
        # Note: Could rarely fail if mutation produces same value
        self.assertTrue(
            policy.confidence_threshold != original_threshold or
            policy.temperature != 1.0  # Other parameters should change
        )
    
    def test_policy_to_dict(self):
        """Test policy serialization."""
        policy = RefinementPolicy()
        policy_dict = policy.to_dict()
        
        self.assertIsInstance(policy_dict, dict)
        self.assertIn('confidence_threshold', policy_dict)
        self.assertIn('temperature', policy_dict)
        self.assertIn('policy_type', policy_dict)


class TestBehavioralDescriptors(unittest.TestCase):
    """Test behavioral descriptor computations."""
    
    def test_descriptor_bounds(self):
        """Test that descriptors stay within bounds."""
        archive = MAPElitesArchive(
            dims=[10, 10],
            bounds=[(0.0, 3.0), (0.0, 1.0)],
            descriptor_names=["entropy", "consistency"]
        )
        
        # Test extreme values
        descriptors_low = np.array([-1.0, -0.5])
        cell_idx = archive.get_cell_index(descriptors_low)
        self.assertEqual(cell_idx[0], 0)
        self.assertEqual(cell_idx[1], 0)
        
        descriptors_high = np.array([5.0, 2.0])
        cell_idx = archive.get_cell_index(descriptors_high)
        self.assertEqual(cell_idx[0], 9)
        self.assertEqual(cell_idx[1], 9)


if __name__ == '__main__':
    unittest.main()