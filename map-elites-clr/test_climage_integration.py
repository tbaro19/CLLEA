"""
Test script to verify CLImage dataset integration.
This tests the data loading pipeline with the actual CLImage dataset.
"""

import sys
from pathlib import Path
import torch

# Add project root to path
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

from src.data.climage_loader import CLImageDataset, create_climage_dataloaders, load_climage_metadata
from src.data.preprocessor import get_train_transforms, get_val_transforms


def test_single_dataset(dataset_name: str, data_dir: str = 'data'):
    """Test loading a single dataset."""
    print(f"\n{'='*60}")
    print(f"Testing {dataset_name.upper()}")
    print(f"{'='*60}")
    
    try:
        # Load metadata
        metadata = load_climage_metadata(dataset_name)
        print(f"\nMetadata: {metadata}")
        
        # Create transforms
        image_size = 32 if 'cifar' in dataset_name else 64
        train_transform = get_train_transforms(image_size=image_size, augmentation=True)
        val_transform = get_val_transforms(image_size=image_size)
        
        # Test train dataset
        print(f"\nLoading training dataset...")
        train_dataset = CLImageDataset(
            dataset_name=dataset_name,
            root=data_dir,
            train=True,
            transform=train_transform,
            download=False
        )
        print(f"✓ Training samples: {len(train_dataset)}")
        print(f"✓ Number of classes: {train_dataset.num_classes}")
        
        # Test a sample
        sample = train_dataset[0]
        print(f"\nSample structure:")
        print(f"  - image shape: {sample['image'].shape}")
        print(f"  - true_label: {sample['true_label']}")
        print(f"  - complementary_label: {sample['complementary_label']}")
        print(f"  - index: {sample['index']}")
        
        # Verify complementary label != true label
        if sample['complementary_label'] == sample['true_label']:
            print(f"⚠️  Warning: Complementary label equals true label!")
        else:
            print(f"✓ Complementary label is valid (different from true label)")
        
        # Test test dataset
        print(f"\nLoading test dataset...")
        test_dataset = CLImageDataset(
            dataset_name=dataset_name,
            root=data_dir,
            train=False,
            transform=val_transform,
            download=False
        )
        print(f"✓ Test samples: {len(test_dataset)}")
        
        # Test dataloaders
        print(f"\nCreating dataloaders...")
        train_loader, val_loader, test_loader = create_climage_dataloaders(
            dataset_name=dataset_name,
            data_dir=data_dir,
            batch_size=32,
            num_workers=0,  # Use 0 for testing
            train_transform=train_transform,
            val_transform=val_transform,
            test_transform=val_transform,
            download=False,
            val_split=0.1
        )
        
        print(f"\nDataloader information:")
        print(f"  - Train batches: {len(train_loader)}")
        print(f"  - Val batches: {len(val_loader)}")
        print(f"  - Test batches: {len(test_loader)}")
        
        # Test batch loading
        print(f"\nTesting batch loading...")
        batch = next(iter(train_loader))
        print(f"  - Batch image shape: {batch['image'].shape}")
        print(f"  - Batch true_label shape: {len(batch['true_label'])}")
        print(f"  - Batch complementary_label shape: {len(batch['complementary_label'])}")
        
        # Verify all complementary labels != true labels
        comp_labels = torch.tensor(batch['complementary_label'])
        true_labels = torch.tensor(batch['true_label'])
        matches = (comp_labels == true_labels).sum().item()
        print(f"  - Valid complementary labels: {len(batch['complementary_label']) - matches}/{len(batch['complementary_label'])}")
        
        print(f"\n✅ {dataset_name} test passed!")
        return True
        
    except FileNotFoundError as e:
        print(f"\n❌ {dataset_name} not found: {e}")
        print(f"   Run: python download_datasets.py --dataset {dataset_name}")
        return False
    except Exception as e:
        print(f"\n❌ Error testing {dataset_name}: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_all_datasets(data_dir: str = 'data'):
    """Test all available CLImage datasets."""
    print("\n" + "="*60)
    print("CLImage Dataset Integration Test")
    print("="*60)
    
    datasets = [
        'clcifar10',
        'clcifar20',
        'clmicro_imagenet10',
        'clmicro_imagenet20'
    ]
    
    results = {}
    for dataset_name in datasets:
        success = test_single_dataset(dataset_name, data_dir)
        results[dataset_name] = success
    
    # Summary
    print("\n" + "="*60)
    print("Test Summary")
    print("="*60)
    for dataset_name, success in results.items():
        status = "✅ PASS" if success else "❌ FAIL"
        print(f"{dataset_name:25s}: {status}")
    
    total_pass = sum(results.values())
    print(f"\nTotal: {total_pass}/{len(datasets)} datasets passed")
    
    if total_pass == len(datasets):
        print("\n🎉 All datasets loaded successfully!")
        print("\nYou can now run training with:")
        print("  python run.py")
    else:
        print("\n⚠️  Some datasets failed to load.")
        print("Run: python download_datasets.py")


def main():
    """Main test function."""
    import argparse
    
    parser = argparse.ArgumentParser(
        description='Test CLImage dataset integration'
    )
    parser.add_argument(
        '--dataset',
        type=str,
        choices=['clcifar10', 'clcifar20', 'clmicro_imagenet10', 'clmicro_imagenet20', 'all'],
        default='all',
        help='Dataset to test (default: all)'
    )
    parser.add_argument(
        '--data-dir',
        type=str,
        default='data',
        help='Directory containing datasets (default: data)'
    )
    
    args = parser.parse_args()
    
    if args.dataset == 'all':
        test_all_datasets(args.data_dir)
    else:
        test_single_dataset(args.dataset, args.data_dir)


if __name__ == '__main__':
    main()
