"""
Download all CLImage datasets from Google Drive.
This script downloads CLCIFAR10/20 and CLMicroImageNet10/20 datasets.
"""

import argparse
from pathlib import Path
from src.data.climage_loader import CLImageDataset


def download_dataset(dataset_name: str, data_dir: str = 'data'):
    """
    Download a specific CLImage dataset.
    
    Args:
        dataset_name: One of 'clcifar10', 'clcifar20', 'clmicro_imagenet10', 'clmicro_imagenet20'
        data_dir: Directory to save datasets
    """
    print(f"\n{'='*60}")
    print(f"Downloading {dataset_name.upper()}")
    print(f"{'='*60}")
    
    try:
        # Create a dummy dataset to trigger download
        # The __init__ will handle downloading
        _ = CLImageDataset(
            dataset_name=dataset_name,
            root=data_dir,
            train=True,
            download=True
        )
        print(f"✓ Successfully downloaded {dataset_name} training set")
        
        # For MicroImageNet, also download test set
        if 'micro' in dataset_name:
            _ = CLImageDataset(
                dataset_name=dataset_name,
                root=data_dir,
                train=False,
                download=True
            )
            print(f"✓ Successfully downloaded {dataset_name} test set")
        
    except Exception as e:
        print(f"✗ Error downloading {dataset_name}: {e}")
        return False
    
    return True


def download_all_datasets(data_dir: str = 'data'):
    """Download all CLImage datasets."""
    datasets = [
        'clcifar10',
        'clcifar20',
        'clmicro_imagenet10',
        'clmicro_imagenet20'
    ]
    
    print("\n" + "="*60)
    print("CLImage Dataset Downloader")
    print("="*60)
    print(f"Downloading datasets to: {Path(data_dir).absolute()}")
    print("\nDatasets to download:")
    for ds in datasets:
        print(f"  - {ds}")
    print()
    
    results = {}
    for dataset_name in datasets:
        success = download_dataset(dataset_name, data_dir)
        results[dataset_name] = success
    
    # Summary
    print("\n" + "="*60)
    print("Download Summary")
    print("="*60)
    for dataset_name, success in results.items():
        status = "✓ Success" if success else "✗ Failed"
        print(f"{dataset_name:25s}: {status}")
    
    total_success = sum(results.values())
    print(f"\nTotal: {total_success}/{len(datasets)} datasets downloaded successfully")
    
    if total_success == len(datasets):
        print("\n🎉 All datasets downloaded successfully!")
        print("\nYou can now run experiments with:")
        print("  python run.py")
    else:
        print("\n⚠️  Some downloads failed. Please check the errors above.")


def main():
    parser = argparse.ArgumentParser(
        description='Download CLImage datasets from Google Drive'
    )
    parser.add_argument(
        '--dataset',
        type=str,
        choices=['clcifar10', 'clcifar20', 'clmicro_imagenet10', 'clmicro_imagenet20', 'all'],
        default='all',
        help='Dataset to download (default: all)'
    )
    parser.add_argument(
        '--data-dir',
        type=str,
        default='data',
        help='Directory to save datasets (default: data)'
    )
    
    args = parser.parse_args()
    
    # Create data directory
    Path(args.data_dir).mkdir(parents=True, exist_ok=True)
    
    if args.dataset == 'all':
        download_all_datasets(args.data_dir)
    else:
        download_dataset(args.dataset, args.data_dir)


if __name__ == '__main__':
    main()
