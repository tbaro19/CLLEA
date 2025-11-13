"""
Quick start script for MAP-Elites-Driven Complementary Label Refinement.
This script provides an easy way to run the full training pipeline.
"""

import os
import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

from src.utils.config import get_default_config
from src.main import main as run_training


def check_dataset(data_dir, dataset_name):
    """Check if dataset exists."""
    data_path = Path(data_dir)
    
    # Check for specific CLImage pickle files
    if 'clcifar' in dataset_name.lower():
        expected_file = data_path / f"{dataset_name}.pkl"
        if not expected_file.exists():
            print(f"⚠️  Warning: Dataset file not found: {expected_file}")
            print("\nTo download CLImage datasets:")
            print("  python download_datasets.py")
            print("\nOr download manually from:")
            print("  https://github.com/ntucllab/CLImage_Dataset")
            return False
    elif 'micro' in dataset_name.lower():
        train_file = data_path / f"{dataset_name}_train.pkl"
        test_file = data_path / f"{dataset_name}_test.pkl"
        if not (train_file.exists() and test_file.exists()):
            print(f"⚠️  Warning: Dataset files not found:")
            print(f"    {train_file}")
            print(f"    {test_file}")
            print("\nTo download CLImage datasets:")
            print("  python download_datasets.py")
            print("\nOr download manually from:")
            print("  https://github.com/ntucllab/CLImage_Dataset")
            return False
    else:
        # Generic check
        if not data_path.exists():
            print(f"⚠️  Warning: Dataset directory not found: {data_dir}")
            print("\nPlease ensure your dataset is in the correct location.")
            return False
    
    return True


def main():
    """Main entry point for quick start."""
    print("="*80)
    print("MAP-Elites-Driven Complementary Label Refinement")
    print("Quick Start Script")
    print("="*80)
    print()
    
    # Get default configuration
    config = get_default_config()
    
    # Quick configuration options
    print("Configuration:")
    print(f"  Dataset: {config.data.dataset_name}")
    print(f"  Data directory: {config.data.data_dir}")
    print(f"  Model: {config.model.model_name}")
    print(f"  Training epochs: {config.training.num_epochs}")
    print(f"  MAP-Elites iterations: {config.map_elites.num_iterations}")
    print(f"  Device: {config.training.device}")
    print()
    
    # Check if dataset exists
    if not check_dataset(config.data.data_dir, config.data.dataset_name):
        print("\n💡 Tip: Run 'python download_datasets.py' to download all CLImage datasets")
        response = input("\nContinue anyway? (y/n): ")
        if response.lower() != 'y':
            print("Exiting...")
            return
    
    # Confirm to start
    print("="*80)
    response = input("Start training? (y/n): ")
    if response.lower() != 'y':
        print("Training cancelled.")
        return
    
    print("\nStarting training...")
    print("="*80)
    print()
    
    try:
        # Run training
        run_training(config)
        
        print("\n" + "="*80)
        print("✅ Training completed successfully!")
        print("="*80)
        print("\nResults saved to:")
        print(f"  - Models: {config.experiment.checkpoint_dir}")
        print(f"  - Visualizations: {config.experiment.output_dir}/visualizations")
        print(f"  - Logs: {config.experiment.log_dir}")
        
    except KeyboardInterrupt:
        print("\n\n⚠️  Training interrupted by user")
    except Exception as e:
        print(f"\n\n❌ Error during training: {e}")
        import traceback
        traceback.print_exc()
        print("\nFor help, please check:")
        print("  - README.md for documentation")
        print("  - config_example.yaml for configuration options")
        print("  - GitHub Issues: https://github.com/yourusername/map-elites-clr/issues")


if __name__ == "__main__":
    main()
