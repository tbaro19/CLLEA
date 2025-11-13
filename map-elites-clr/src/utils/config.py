"""
Configuration management for MAP-Elites-driven Complementary Label Refinement.
"""

import os
from dataclasses import dataclass, field
from typing import List, Optional, Dict, Any
import yaml


@dataclass
class DataConfig:
    """Data-related configuration."""
    dataset_name: str = "climage"
    data_dir: str = "data/climage"
    num_classes: int = 10
    image_size: int = 224
    batch_size: int = 32
    num_workers: int = 4
    train_split: float = 0.8
    val_split: float = 0.1
    test_split: float = 0.1
    augmentation: bool = True


@dataclass
class ModelConfig:
    """Model architecture configuration."""
    model_name: str = "resnet18"
    pretrained: bool = True
    dropout_rate: float = 0.5
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    optimizer: str = "adam"
    scheduler: str = "cosine"
    warmup_epochs: int = 5


@dataclass
class MAPElitesConfig:
    """MAP-Elites algorithm configuration."""
    # Archive settings
    archive_dims: List[int] = field(default_factory=lambda: [10, 10])
    behavior_descriptors: List[str] = field(default_factory=lambda: ["entropy", "consistency"])
    
    # Evolution settings
    num_iterations: int = 100
    initial_population: int = 50
    mutation_rate: float = 0.1
    mutation_strength: float = 0.2
    
    # Behavioral bounds
    entropy_bounds: tuple = (0.0, 3.0)  # Log scale entropy
    consistency_bounds: tuple = (0.0, 1.0)  # Cosine similarity
    confidence_bounds: tuple = (0.0, 1.0)  # Prediction confidence
    
    # Evaluation
    evaluation_epochs: int = 3
    elite_selection_k: int = 5
    ensemble_method: str = "soft_voting"  # "soft_voting", "hard_voting", "weighted"


@dataclass
class RefinementPolicyConfig:
    """Label refinement policy configuration."""
    policy_type: str = "confidence_based"  # "confidence_based", "neighbor_based", "hybrid"
    confidence_threshold: float = 0.7
    neighbor_k: int = 10
    temperature: float = 1.0
    mixup_alpha: float = 0.2
    label_smoothing: float = 0.1
    use_model_confidence: bool = True
    use_neighbor_consistency: bool = True


@dataclass
class TrainingConfig:
    """Training configuration."""
    num_epochs: int = 100
    early_stopping_patience: int = 15
    save_frequency: int = 10
    eval_frequency: int = 5
    device: str = "cuda"
    seed: int = 42
    use_mixed_precision: bool = True
    gradient_clip_norm: float = 1.0


@dataclass
class ExperimentConfig:
    """Main experiment configuration."""
    experiment_name: str = "map_elites_clr"
    output_dir: str = "experiments/results"
    log_dir: str = "experiments/logs"
    checkpoint_dir: str = "experiments/checkpoints"
    use_wandb: bool = False
    wandb_project: str = "map-elites-clr"
    wandb_entity: Optional[str] = None
    save_visualizations: bool = True
    verbose: int = 1


@dataclass
class Config:
    """Main configuration container."""
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    map_elites: MAPElitesConfig = field(default_factory=MAPElitesConfig)
    refinement: RefinementPolicyConfig = field(default_factory=RefinementPolicyConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    experiment: ExperimentConfig = field(default_factory=ExperimentConfig)

    @classmethod
    def from_yaml(cls, yaml_path: str) -> "Config":
        """Load configuration from YAML file."""
        with open(yaml_path, 'r') as f:
            config_dict = yaml.safe_load(f)
        
        return cls(
            data=DataConfig(**config_dict.get('data', {})),
            model=ModelConfig(**config_dict.get('model', {})),
            map_elites=MAPElitesConfig(**config_dict.get('map_elites', {})),
            refinement=RefinementPolicyConfig(**config_dict.get('refinement', {})),
            training=TrainingConfig(**config_dict.get('training', {})),
            experiment=ExperimentConfig(**config_dict.get('experiment', {}))
        )

    def to_yaml(self, yaml_path: str):
        """Save configuration to YAML file."""
        config_dict = {
            'data': self.data.__dict__,
            'model': self.model.__dict__,
            'map_elites': self.map_elites.__dict__,
            'refinement': self.refinement.__dict__,
            'training': self.training.__dict__,
            'experiment': self.experiment.__dict__
        }
        
        os.makedirs(os.path.dirname(yaml_path), exist_ok=True)
        with open(yaml_path, 'w') as f:
            yaml.dump(config_dict, f, default_flow_style=False)

    def to_dict(self) -> Dict[str, Any]:
        """Convert configuration to dictionary."""
        return {
            'data': self.data.__dict__,
            'model': self.model.__dict__,
            'map_elites': self.map_elites.__dict__,
            'refinement': self.refinement.__dict__,
            'training': self.training.__dict__,
            'experiment': self.experiment.__dict__
        }


def get_default_config() -> Config:
    """Get default configuration."""
    return Config()


def create_experiment_dirs(config: Config):
    """Create necessary directories for experiment."""
    dirs = [
        config.experiment.output_dir,
        config.experiment.log_dir,
        config.experiment.checkpoint_dir,
        os.path.join(config.experiment.output_dir, "visualizations"),
        os.path.join(config.experiment.output_dir, "elites"),
        os.path.join(config.experiment.output_dir, "metrics")
    ]
    
    for dir_path in dirs:
        os.makedirs(dir_path, exist_ok=True)