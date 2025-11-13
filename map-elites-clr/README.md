# MAP-Elites-Driven Complementary Label Refinement under Weak Supervision

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-red.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

This project implements a novel approach to **Complementary Label Learning (CLL)** using **MAP-Elites**, a quality-diversity evolutionary algorithm. Instead of relying on exact ground-truth labels, we train classifiers using complementary labels (labels indicating what an instance is NOT), while MAP-Elites explores diverse label refinement strategies to improve model performance under weak supervision.

## 🎯 Key Features

- **MAP-Elites Algorithm**: Quality-diversity optimization for label refinement
- **Complementary Label Learning**: Train with weak supervision using complementary labels
- **Diverse Refinement Policies**: Explore multiple strategies for pseudo-label generation
- **CLImage Dataset Support**: Built-in support for the CLImage benchmark dataset
- **Rich Visualizations**: Archive heatmaps, fitness evolution, and training curves
- **Flexible Architecture**: Easy to extend with custom models and policies

## 📋 Table of Contents

- [Installation](#installation)
- [Quick Start](#quick-start)
- [Dataset Preparation](#dataset-preparation)
- [Project Structure](#project-structure)
- [Usage](#usage)
- [Configuration](#configuration)
- [Methodology](#methodology)
- [Results](#results)
- [Citation](#citation)

## 🚀 Installation

### Prerequisites

- Python 3.8 or higher
- CUDA-capable GPU (recommended)
- 8GB+ RAM

### Install from source

```bash
# Clone the repository
git clone https://github.com/yourusername/map-elites-clr.git
cd map-elites-clr

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Download CLImage datasets
python download_datasets.py

# Install in development mode
pip install -e .
```

### Install via pip

```bash
pip install map-elites-clr
```

## ⚡ Quick Start

### Download Dataset

```bash
# Automatic download (easiest)
python download_datasets.py

# Or download specific dataset
python download_datasets.py --dataset clcifar10
```

Available datasets:
- `clcifar10`: CIFAR-10 with complementary labels
- `clcifar20`: CIFAR-20 with complementary labels  
- `clmicro_imagenet10`: MicroImageNet-10 with complementary labels
- `clmicro_imagenet20`: MicroImageNet-20 with complementary labels

### Basic Training

```python
from src.utils.config import get_default_config
from src.main import main

# Get default configuration
config = get_default_config()

# Customize settings
config.data.data_dir = "data/climage"
config.training.num_epochs = 50
config.map_elites.num_iterations = 100

# Run training
main(config)
```

### Command Line Interface

```bash
# Basic training with default settings
python src/main.py --data_dir data/climage

# Custom configuration
python src/main.py --config configs/custom_config.yaml

# Specify training parameters
python src/main.py \
    --data_dir data/climage \
    --num_epochs 100 \
    --batch_size 64 \
    --device cuda
```

## 📊 Dataset Preparation

### CLImage Dataset

Download the CLImage dataset from [NTU CLLab](https://github.com/ntucllab/CLImage_Dataset):

```bash
# Create data directory
mkdir -p data/climage

# Download and extract CLImage dataset
# Follow instructions at: https://github.com/ntucllab/CLImage_Dataset

# Expected structure:
# data/climage/
#   ├── train/
#   │   ├── class1/
#   │   ├── class2/
#   │   └── ...
#   ├── val/
#   └── test/
```

### Custom Dataset

To use your own dataset, organize it in the following structure:

```
your_dataset/
├── train/
│   ├── class1/
│   │   ├── img1.jpg
│   │   └── ...
│   ├── class2/
│   └── ...
├── val/
└── test/
```

## 📁 Project Structure

```
map-elites-clr/
├── src/
│   ├── main.py                    # Main training script
│   ├── data/                      # Data loading and preprocessing
│   │   ├── climage_loader.py      # CLImage dataset loader
│   │   └── preprocessor.py        # Image transformations
│   ├── models/                    # Neural network models
│   │   ├── neural_network.py      # Base classifiers (ResNet, VGG, etc.)
│   │   └── clr_model.py          # CLL model with loss functions
│   ├── map_elites/               # MAP-Elites algorithm
│   │   ├── archive.py            # Elite archive management
│   │   ├── fitness.py            # Fitness evaluation
│   │   └── evolution.py          # Evolutionary operators
│   ├── weak_supervision/         # Label refinement
│   │   ├── complementary_labels.py  # Label utilities
│   │   └── label_refiner.py      # Refinement policies
│   └── utils/                    # Utilities
│       ├── config.py             # Configuration management
│       └── visualization.py      # Plotting functions
├── data/                         # Dataset directory
├── experiments/                  # Results and checkpoints
├── tests/                        # Unit tests
├── requirements.txt              # Dependencies
├── setup.py                      # Package setup
└── README.md                     # This file
```

## 🎮 Usage

### Training Pipeline

The training process consists of three phases:

1. **Baseline Training**: Train with original complementary labels
2. **MAP-Elites Refinement**: Evolve diverse label refinement policies
3. **Final Training**: Train with ensemble-refined pseudo-labels

```python
# Phase 1: Baseline
baseline_model = train_baseline(model, train_loader, val_loader)

# Phase 2: MAP-Elites
archive = run_map_elites(config, model, train_loader, val_loader)
elite_policies = archive.get_top_k_elites(k=5)

# Phase 3: Refinement & Final Training
refined_labels = ensemble_refine(train_loader, elite_policies)
final_model = train_final(model, train_loader, val_loader, refined_labels)
```

### Evaluation

```python
from src.models.neural_network import create_model
import torch

# Load trained model
model = create_model('resnet18', num_classes=10)
model.load_state_dict(torch.load('experiments/checkpoints/final_model.pth'))
model.eval()

# Evaluate on test set
test_accuracy = evaluate(model, test_loader)
print(f"Test Accuracy: {test_accuracy:.4f}")
```

### Visualization

```python
from src.utils.visualization import (
    plot_elite_map,
    plot_fitness_evolution,
    plot_training_curves
)

# Load archive
archive = MAPElitesArchive.load('experiments/checkpoints/archive')

# Generate visualizations
plot_elite_map(archive, save_path='elite_map.png')
plot_fitness_evolution(archive, save_path='fitness_evolution.png')
```

## ⚙️ Configuration

Configuration can be specified via YAML files or programmatically:

### YAML Configuration

```yaml
data:
  dataset_name: "climage"
  data_dir: "data/climage"
  num_classes: 10
  batch_size: 32
  image_size: 224

model:
  model_name: "resnet18"
  pretrained: true
  learning_rate: 0.001

map_elites:
  archive_dims: [10, 10]
  behavior_descriptors: ["entropy", "consistency"]
  num_iterations: 100
  initial_population: 50
  mutation_rate: 0.1

training:
  num_epochs: 100
  device: "cuda"
  seed: 42
```

### Programmatic Configuration

```python
from src.utils.config import Config, DataConfig, MAPElitesConfig

config = Config(
    data=DataConfig(
        data_dir="data/climage",
        batch_size=64
    ),
    map_elites=MAPElitesConfig(
        num_iterations=200,
        archive_dims=[15, 15]
    )
)
```

## 🔬 Methodology

### Complementary Label Learning

Given a dataset with complementary labels $\bar{y}_i$ (indicating what class $x_i$ is NOT), we aim to learn a classifier $f_\theta$ that predicts true labels.

**Complementary Loss:**
$$
\mathcal{L}_{comp}(f_\theta, x_i, \bar{y}_i) = -\log\left(\sum_{j \neq \bar{y}_i} p_j(x_i)\right)
$$

### MAP-Elites for Label Refinement

MAP-Elites maintains an archive of elite refinement policies across a behavioral space:

1. **Behavioral Descriptors**:
   - **Entropy**: Prediction uncertainty
   - **Consistency**: Label agreement with neighbors
   - **Confidence**: Average prediction confidence

2. **Refinement Policy**:
   - Confidence threshold
   - Temperature for soft labels
   - Neighbor-based smoothing
   - Mixup parameters

3. **Evolution**:
   - Select elite from archive
   - Mutate policy parameters
   - Evaluate on validation set
   - Add to archive if improves cell

### Ensemble Refinement

Top-k elites generate ensemble pseudo-labels:

$$
\tilde{y}_i = \arg\max_j \frac{1}{k}\sum_{p=1}^k \text{Policy}_p(x_i)_j
$$

## 📈 Results

Expected improvements using MAP-Elites refinement:

| Dataset | Baseline Acc | MAP-Elites Acc | Improvement |
|---------|-------------|----------------|-------------|
| CLImage | ~65%        | ~72%           | +7%         |
| CIFAR-10| ~58%        | ~66%           | +8%         |

**Archive Coverage**: Typically 40-60% of cells filled  
**Diversity**: Multiple refinement strategies discovered

## 🧪 Testing

Run the test suite:

```bash
# Run all tests
pytest tests/

# Run specific test file
pytest tests/test_map_elites.py

# With coverage
pytest --cov=src tests/
```

## 📚 Citation

If you use this code in your research, please cite:

```bibtex
@software{map_elites_clr2025,
  title={MAP-Elites-Driven Complementary Label Refinement under Weak Supervision},
  author={Thai Bao Huynh},
  year={2025},
  url={https://github.com/yourusername/map-elites-clr}
}
```

## 📝 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- [CLImage Dataset](https://github.com/ntucllab/CLImage_Dataset) by NTU CLLab
- MAP-Elites algorithm by Mouret & Clune (2015)
- Complementary Label Learning by Ishida et al. (2017)

## 📧 Contact

Thai Bao Huynh - 23520105@gm.uit.edu.vn

Project Link: [https://github.com/yourusername/map-elites-clr](https://github.com/yourusername/map-elites-clr)

---

**Note**: This is a research project. Results may vary depending on dataset, hyperparameters, and computational resources.

## Usage

To run the MAP-Elites-Driven CLR process, execute the following command:

```
python src/main.py
```

## Contributing

Contributions are welcome! Please feel free to submit a pull request or open an issue for any suggestions or improvements.

## License

This project is licensed under the MIT License. See the LICENSE file for more details.