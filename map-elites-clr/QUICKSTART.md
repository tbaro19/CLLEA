# Quick Start Guide

Get started with MAP-Elites-Driven Complementary Label Refinement in 5 minutes!

## 🚀 Installation

```bash
# Clone the repository
git clone https://github.com/yourusername/map-elites-clr.git
cd map-elites-clr

# Create virtual environment
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

## 📊 Dataset Setup

### Option 1: Automatic Download (Easiest)

Download CLImage datasets automatically using our helper script:

```bash
# Download all datasets (CLCIFAR10/20, CLMicroImageNet10/20)
python download_datasets.py

# Or download a specific dataset
python download_datasets.py --dataset clcifar10
python download_datasets.py --dataset clmicro_imagenet10
```

This will download datasets from Google Drive to the `data/` directory.

**Available datasets:**
- `clcifar10`: CIFAR-10 with complementary labels (10 classes)
- `clcifar20`: CIFAR-20 with complementary labels (20 classes)
- `clmicro_imagenet10`: MicroImageNet with complementary labels (10 classes)
- `clmicro_imagenet20`: MicroImageNet with complementary labels (20 classes)

### Option 2: Manual Download

1. Visit the [CLImage Dataset repository](https://github.com/ntucllab/CLImage_Dataset)
2. Download the desired dataset pickle files
3. Place them in `data/` directory:
   ```
   data/
   ├── clcifar10.pkl
   ├── clcifar20.pkl
   ├── clmicro_imagenet10_train.pkl
   ├── clmicro_imagenet10_test.pkl
   ├── clmicro_imagenet20_train.pkl
   └── clmicro_imagenet20_test.pkl
   ```

### Option 3: Use Your Own Dataset

If you have a custom dataset, you'll need to modify the data loader.
See `src/data/climage_loader.py` for reference.

## 🎮 Running the Code

### Method 1: Simple Run Script (Easiest)

```bash
python run.py
```

This will:
- Use default configuration
- Check for dataset
- Run full training pipeline
- Save results to `experiments/`

### Method 2: Command Line

```bash
# Basic training
python src/main.py --data_dir data/climage

# With custom parameters
python src/main.py \
    --data_dir data/climage \
    --num_epochs 100 \
    --batch_size 64 \
    --device cuda
```

### Method 3: Python Script

```python
from src.utils.config import get_default_config
from src.main import main

# Get and customize config
config = get_default_config()
config.training.num_epochs = 50
config.data.batch_size = 32

# Run training
main(config)
```

### Method 4: Custom Configuration File

```bash
# Create your config (see config_example.yaml)
cp config_example.yaml my_config.yaml

# Edit my_config.yaml with your settings

# Run with custom config
python src/main.py --config my_config.yaml
```

## 📈 Understanding the Output

After training, you'll find:

```
experiments/
├── checkpoints/
│   ├── final_model.pth        # Trained model
│   ├── archive.pkl            # MAP-Elites archive
│   └── archive.json           # Archive metadata
├── results/
│   └── visualizations/
│       ├── elite_map.png       # Behavioral archive heatmap
│       ├── fitness_evolution.png  # Training progress
│       └── training_curves.png    # Loss & accuracy
└── logs/
    └── training.log           # Detailed logs
```

## 🎯 What Happens During Training?

### Phase 1: Baseline (10 epochs)
- Train with original complementary labels
- Establishes performance baseline

### Phase 2: MAP-Elites (100 iterations)
- Evolves diverse label refinement policies
- Each policy tries different strategies
- Best policies saved in archive

### Phase 3: Final Training (100 epochs)
- Uses ensemble of best policies
- Refines complementary labels
- Trains final model

## 📊 Expected Results

Typical improvements on CLImage:
- **Baseline accuracy**: ~65%
- **MAP-Elites accuracy**: ~72%
- **Improvement**: +7%

Training time (GPU):
- Baseline: ~10 minutes
- MAP-Elites: ~2-3 hours
- Final training: ~1 hour
- **Total**: ~4 hours

## 🔧 Troubleshooting

### "CUDA out of memory"
```python
# Reduce batch size
config.data.batch_size = 16
```

### "Dataset not found"
```bash
# Check data directory
ls data/climage/train/
```

### Slow training
```python
# Reduce MAP-Elites iterations
config.map_elites.num_iterations = 50

# Use fewer evaluation epochs
config.map_elites.evaluation_epochs = 2
```

## 📖 Next Steps

1. **Read the full [README.md](README.md)** for detailed documentation
2. **Explore [config_example.yaml](config_example.yaml)** for all options
3. **Check [tests/](tests/)** for usage examples
4. **See [CONTRIBUTING.md](CONTRIBUTING.md)** to contribute

## 🆘 Getting Help

- 📧 Email: 23520105@gm.uit.edu.vn
- 🐛 Issues: [GitHub Issues](https://github.com/yourusername/map-elites-clr/issues)
- 💬 Discussions: [GitHub Discussions](https://github.com/yourusername/map-elites-clr/discussions)

Happy training! 🎉
