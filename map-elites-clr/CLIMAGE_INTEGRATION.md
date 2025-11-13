# CLImage Dataset Integration

This document describes the integration of the official CLImage Dataset into the MAP-Elites-CLR project.

## What Changed

### 1. Data Loader (`src/data/climage_loader.py`)
- **Complete rewrite** to match official CLImage_Dataset structure
- Loads pickle files (.pkl) instead of image folders
- Supports automatic downloads from Google Drive using `gdown`
- Implements data cleaning to filter noisy samples (where CL == true label)
- Handles 4 dataset variants:
  - `clcifar10`: CIFAR-10 with complementary labels (10 classes, 32×32)
  - `clcifar20`: CIFAR-20 with complementary labels (20 classes, 32×32)
  - `clmicro_imagenet10`: MicroImageNet-10 with complementary labels (10 classes, 64×64)
  - `clmicro_imagenet20`: MicroImageNet-20 with complementary labels (20 classes, 64×64)

### 2. Dataset Download Script (`download_datasets.py`)
- **New file** for easy dataset downloading
- Downloads datasets from Google Drive automatically
- Can download all datasets or specific ones
- Shows progress and provides download instructions

### 3. Integration Test (`test_climage_integration.py`)
- **New file** to verify dataset integration
- Tests all 4 dataset variants
- Validates data structure and complementary labels
- Provides detailed diagnostics

### 4. Dependencies (`requirements.txt`)
- Added `gdown>=4.7.1` for Google Drive downloads

### 5. Quick Start Script (`run.py`)
- Updated dataset checking logic
- Now checks for specific pickle files
- Provides helpful download instructions

### 6. Main Training Script (`src/main.py`)
- Updated to use new `dataset_name` parameter
- Passes correct arguments to data loader
- Properly handles different dataset variants

### 7. Configuration (`config_example.yaml`)
- Updated with correct dataset names
- Added comments explaining options
- Set appropriate image sizes (32 for CIFAR, 64 for MicroImageNet)
- Updated train/val split to match CLImage convention (90/10)

### 8. Documentation
- **README.md**: Added dataset download section with automatic download instructions
- **QUICKSTART.md**: Updated dataset setup with three options (automatic, manual, custom)

## Dataset Structure

The CLImage datasets use pickle format with this structure:

```python
{
    'images': [...],         # List of numpy arrays (H×W×3)
    'cl_labels': [...],      # Complementary labels (what image is NOT)
    'ord_labels': [...]      # True/ordinary labels (ground truth)
}
```

### Data Cleaning

The loader automatically filters out **noisy samples** where the complementary label equals the true label. This is important because complementary labels should indicate what the image is NOT.

Example:
- True label: 3 (cat)
- Valid complementary label: 5 (dog) ✅
- Invalid complementary label: 3 (cat) ❌ (filtered out)

## How to Use

### 1. Download Datasets

```bash
# Download all datasets
python download_datasets.py

# Or download specific dataset
python download_datasets.py --dataset clcifar10
```

### 2. Test Integration

```bash
# Test all datasets
python test_climage_integration.py

# Or test specific dataset
python test_climage_integration.py --dataset clcifar10
```

### 3. Run Training

```bash
# Quick start (uses clcifar10 by default)
python run.py

# Or use main.py with custom config
python src/main.py --config config_example.yaml
```

### 4. Custom Configuration

Edit `config_example.yaml`:

```yaml
data:
  dataset_name: "clcifar10"  # or clcifar20, clmicro_imagenet10, clmicro_imagenet20
  data_dir: "data"
  num_classes: 10  # 10 or 20 depending on dataset
  image_size: 32  # 32 for CIFAR, 64 for MicroImageNet
```

## File Locations

After download, datasets are stored as:

```
data/
├── clcifar10.pkl
├── clcifar20.pkl
├── clmicro_imagenet10_train.pkl
├── clmicro_imagenet10_test.pkl
├── clmicro_imagenet20_train.pkl
└── clmicro_imagenet20_test.pkl
```

## Dataset Information

| Dataset | Classes | Image Size | Train Samples | Test Samples |
|---------|---------|------------|---------------|--------------|
| CLCIFAR10 | 10 | 32×32 | ~50,000 | ~10,000 |
| CLCIFAR20 | 20 | 32×32 | ~50,000 | ~10,000 |
| CLMicroImageNet10 | 10 | 64×64 | ~9,000 | ~1,000 |
| CLMicroImageNet20 | 20 | 64×64 | ~18,000 | ~2,000 |

## References

- **CLImage Dataset Repository**: https://github.com/ntucllab/CLImage_Dataset
- **Paper**: "Learning with Complementary Labels" (NTU CLLab)

## Troubleshooting

### Download Issues

If automatic download fails:

1. Manually download from Google Drive:
   - CLCIFAR10: https://drive.google.com/file/d/1uNLqmRUkHzZGiSsCtV2-fHoDbtKPnVt2/view
   - CLCIFAR20: https://drive.google.com/file/d/1PhZsyoi1dAHDGlmB4QIJvDHLf_JBsFeP/view
   - CLMicroImageNet10: Links in CLImage_Dataset repo
   - CLMicroImageNet20: Links in CLImage_Dataset repo

2. Place `.pkl` files in `data/` directory

### Import Errors

If you see import errors:

```bash
pip install -r requirements.txt
```

Make sure `gdown`, `torch`, `torchvision`, and `Pillow` are installed.

### File Not Found

If dataset files are not found:

1. Check that files are in `data/` directory
2. Check file names match exactly (e.g., `clcifar10.pkl`)
3. Run `python test_climage_integration.py` for diagnostics

## Next Steps

Once datasets are downloaded and tested:

1. ✅ Run quick test: `python test_climage_integration.py`
2. ✅ Start training: `python run.py`
3. ✅ Monitor results in `experiments/` directory
4. ✅ View visualizations in `experiments/results/visualizations/`

Enjoy experimenting with MAP-Elites-driven Complementary Label Refinement! 🚀
