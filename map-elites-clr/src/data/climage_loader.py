"""
CLImage dataset loader with support for complementary labels.
Handles the CLImage dataset from NTU CLLab.
Uses the official CLImage_Dataset repository structure.
"""

import os
import sys
import json
import pickle
import numpy as np
from typing import Dict, List, Tuple, Optional
from pathlib import Path
import torch
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import gdown
from copy import deepcopy

# Add CLImage_Dataset to path if it exists
climage_repo_path = Path(__file__).parent.parent.parent / "CLImage_Dataset"
if climage_repo_path.exists():
    sys.path.insert(0, str(climage_repo_path))


class CLImageDataset(Dataset):
    """
    CLImage Dataset wrapper for CLCIFAR and CLMicroImageNet.
    
    Supports:
    - CLCIFAR10/20: Human-annotated complementary labels from CIFAR
    - CLMicroImageNet10/20: Human-annotated complementary labels from MicroImageNet
    """
    
    def __init__(
        self,
        dataset_name: str = 'clcifar10',  # 'clcifar10', 'clcifar20', 'clmicro_imagenet10', 'clmicro_imagenet20'
        root: str = 'data',
        train: bool = True,
        transform=None,
        download: bool = True,
        data_cleaning_rate: float = 0.0
    ):
        """
        Args:
            dataset_name: Name of the dataset
            root: Root directory for data
            train: Whether to load training or test set
            transform: Image transformations
            download: Whether to download if not exists
            data_cleaning_rate: Rate of noise to remove (0.0-1.0)
        """
        self.dataset_name = dataset_name.lower()
        self.root = Path(root)
        self.train = train
        self.transform = transform
        self.data_cleaning_rate = data_cleaning_rate
        
        # Dataset URLs
        self.dataset_urls = {
            'clcifar10': '1uNLqmRUkHzZGiSsCtV2-fHoDbtKPnVt2',
            'clcifar20': '1PhZsyoi1dAHDGlmB4QIJvDHLf_JBsFeP',
            'clmicro_imagenet10_train': '1k02mwMpnBUM9de7TiJLBaCuS8myGuYFx',
            'clmicro_imagenet10_test': '1e8fZN8swbg9wc6BSOC0A5KHIqCY2C7me',
            'clmicro_imagenet20_train': '1Urdxs_QTxbb1gDBpmjP09Q35btckI3_d',
            'clmicro_imagenet20_test': '1EdBCrifSrIIUg1ioPWA-ZLEHO53P4NPl',
        }
        
        # Setup
        self.root.mkdir(parents=True, exist_ok=True)
        
        # Load data
        self._load_data(download)
        
        # Setup attributes
        self.num_classes = self._get_num_classes()
    
    def _get_num_classes(self) -> int:
        """Get number of classes for dataset."""
        if '10' in self.dataset_name:
            return 10
        elif '20' in self.dataset_name:
            return 20
        return 10
    
    def _get_dataset_path(self) -> Path:
        """Get path to dataset file."""
        if 'cifar' in self.dataset_name:
            return self.root / f"{self.dataset_name}.pkl"
        else:
            # MicroImageNet
            suffix = 'train' if self.train else 'test'
            return self.root / f"{self.dataset_name}_{suffix}.pkl"
    
    def _download_dataset(self, gid: str, output_path: Path):
        """Download dataset from Google Drive."""
        print(f"Downloading {output_path.name}...")
        try:
            gdown.download(id=gid, output=str(output_path), quiet=False)
            print(f"Downloaded to {output_path}")
        except Exception as e:
            print(f"Error downloading: {e}")
            print(f"\nPlease manually download from:")
            print(f"https://drive.google.com/file/d/{gid}/view")
            print(f"And save to: {output_path}")
            raise
    
    def _load_data(self, download: bool):
        """Load dataset from pickle file."""
        dataset_path = self._get_dataset_path()
        
        # Download if needed
        if not dataset_path.exists() and download:
            if 'cifar' in self.dataset_name:
                gid = self.dataset_urls[self.dataset_name]
                self._download_dataset(gid, dataset_path)
            else:
                # MicroImageNet
                suffix = 'train' if self.train else 'test'
                key = f"{self.dataset_name}_{suffix}"
                gid = self.dataset_urls[key]
                self._download_dataset(gid, dataset_path)
        
        if not dataset_path.exists():
            raise FileNotFoundError(
                f"Dataset not found at {dataset_path}. "
                f"Please download it manually or set download=True"
            )
        
        # Load pickle
        print(f"Loading {dataset_path}...")
        with open(dataset_path, 'rb') as f:
            data = pickle.load(f)
        
        # Process data based on dataset type
        if 'cifar' in self.dataset_name:
            self._process_cifar_data(data)
        else:
            self._process_microimagenet_data(data)
    
    def _process_cifar_data(self, data: Dict):
        """Process CLCIFAR data."""
        if self.train:
            # Training: use complementary labels
            # Filter out noisy samples where cl == ord_label
            self.complementary_labels = []
            self.images = []
            self.true_labels = []
            
            noise_data = {'cl': [], 'images': [], 'true': []}
            
            for i in range(len(data['cl_labels'])):
                cl = data['cl_labels'][i][0]  # Complementary label
                true_label = data['ord_labels'][i]  # True label
                
                if cl != true_label:
                    # Valid complementary label
                    self.complementary_labels.append(cl)
                    self.images.append(data['images'][i])
                    self.true_labels.append(true_label)
                else:
                    # Noisy sample (cl == true label)
                    noise_data['cl'].append(cl)
                    noise_data['images'].append(data['images'][i])
                    noise_data['true'].append(true_label)
            
            # Apply data cleaning
            if self.data_cleaning_rate > 0:
                noise_num = int(len(noise_data['images']) * self.data_cleaning_rate)
                self.complementary_labels.extend(noise_data['cl'][noise_num:])
                self.images.extend(noise_data['images'][noise_num:])
                self.true_labels.extend(noise_data['true'][noise_num:])
            
            # Shuffle
            indices = np.arange(len(self.images))
            np.random.shuffle(indices)
            self.complementary_labels = [self.complementary_labels[i] for i in indices]
            self.images = [self.images[i] for i in indices]
            self.true_labels = [self.true_labels[i] for i in indices]
        else:
            # Test: use true labels
            self.images = data['images']
            self.true_labels = data['ord_labels']
            self.complementary_labels = self.true_labels  # For compatibility
    
    def _process_microimagenet_data(self, data: Dict):
        """Process CLMicroImageNet data."""
        if self.train:
            # Training: use complementary labels
            self.complementary_labels = []
            self.images = []
            self.true_labels = []
            
            noise_data = {'cl': [], 'images': [], 'true': []}
            
            for i in range(len(data['cl_labels'])):
                cl = data['cl_labels'][i][0]
                true_label = data['ord_labels'][i]
                
                if cl != true_label:
                    self.complementary_labels.append(cl)
                    self.images.append(data['images'][i])
                    self.true_labels.append(true_label)
                else:
                    noise_data['cl'].append(cl)
                    noise_data['images'].append(data['images'][i])
                    noise_data['true'].append(true_label)
            
            # Apply data cleaning
            if self.data_cleaning_rate > 0:
                noise_num = int(len(noise_data['images']) * self.data_cleaning_rate)
                self.complementary_labels.extend(noise_data['cl'][noise_num:])
                self.images.extend(noise_data['images'][noise_num:])
                self.true_labels.extend(noise_data['true'][noise_num:])
            
            # Shuffle
            indices = np.arange(len(self.images))
            np.random.shuffle(indices)
            self.complementary_labels = [self.complementary_labels[i] for i in indices]
            self.images = [self.images[i] for i in indices]
            self.true_labels = [self.true_labels[i] for i in indices]
        else:
            # Test: use true labels
            self.images = data['images']
            self.true_labels = data['ord_labels']
            self.complementary_labels = self.true_labels
    
    def __len__(self) -> int:
        return len(self.images)
    
    def __getitem__(self, idx: int) -> Dict:
        """
        Returns:
            dict containing:
                - image: Transformed image tensor
                - true_label: Ground truth label (for evaluation only)
                - complementary_label: Complementary label for training
                - index: Sample index
        """
        img = self.images[idx]
        
        # Convert to PIL Image if numpy array
        if isinstance(img, np.ndarray):
            img = Image.fromarray(img)
        
        if self.transform:
            img = self.transform(img)
        
        return {
            'image': img,
            'true_label': self.true_labels[idx],
            'complementary_label': self.complementary_labels[idx],
            'index': idx
        }
    
    def get_num_classes(self) -> int:
        """Return number of classes."""
        return self.num_classes


def create_climage_dataloaders(
    dataset_name: str = 'clcifar10',
    data_dir: str = 'data',
    batch_size: int = 32,
    num_workers: int = 4,
    train_transform=None,
    val_transform=None,
    test_transform=None,
    download: bool = True,
    val_split: float = 0.1
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """
    Create train, validation, and test dataloaders for CLImage dataset.
    
    Args:
        dataset_name: 'clcifar10', 'clcifar20', 'clmicro_imagenet10', 'clmicro_imagenet20'
        data_dir: Root directory for datasets
        batch_size: Batch size for dataloaders
        num_workers: Number of worker processes
        train_transform: Transforms for training set
        val_transform: Transforms for validation set
        test_transform: Transforms for test set
        download: Whether to download dataset if not exists
        val_split: Fraction of training data for validation
    
    Returns:
        Tuple of (train_loader, val_loader, test_loader)
    """
    # Load full training dataset
    full_train_dataset = CLImageDataset(
        dataset_name=dataset_name,
        root=data_dir,
        train=True,
        transform=train_transform,
        download=download
    )
    
    # Split into train and validation
    n_samples = len(full_train_dataset)
    n_val = int(n_samples * val_split)
    n_train = n_samples - n_val
    
    train_dataset, val_dataset = torch.utils.data.random_split(
        full_train_dataset,
        [n_train, n_val]
    )
    
    # Update validation transform
    if val_transform is not None:
        val_dataset = deepcopy(val_dataset)
        val_dataset.dataset.transform = val_transform
    
    # Load test dataset
    test_dataset = CLImageDataset(
        dataset_name=dataset_name,
        root=data_dir,
        train=False,
        transform=test_transform if test_transform else val_transform,
        download=download
    )
    
    # Create dataloaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )
    
    print(f"\nDataset: {dataset_name}")
    print(f"Train samples: {len(train_dataset)}")
    print(f"Val samples: {len(val_dataset)}")
    print(f"Test samples: {len(test_dataset)}")
    print(f"Num classes: {full_train_dataset.num_classes}")
    
    return train_loader, val_loader, test_loader


def load_climage_metadata(dataset_name: str = 'clcifar10') -> Dict:
    """Load CLImage dataset metadata."""
    if '10' in dataset_name:
        num_classes = 10
    elif '20' in dataset_name:
        num_classes = 20
    else:
        num_classes = 10
    
    return {
        'dataset_name': dataset_name,
        'num_classes': num_classes,
        'has_complementary_labels': True,
        'source': 'CLImage_Dataset (NTU CLLab)'
    }