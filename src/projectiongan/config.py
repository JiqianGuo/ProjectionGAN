"""Validated JSON configuration for independent training and prediction commands."""
from dataclasses import dataclass, asdict, fields
import json
import math
from pathlib import Path


@dataclass(frozen=True)
class TrainConfig:
    epochs: int = 10000
    batch_size: int = 100
    discriminator_steps: int = 1
    gradient_penalty_weight: float = 10.0
    noise_std: float = 1.0
    latent_size: int = 128
    max_samples: int | None = 2000
    test_fraction: float = 0.1
    learning_rate: float = 0.0002
    decay_steps: int = 400
    decay_rate: float = 0.9
    save_every: int = 5
    seed: int | None = None

    def validate(self):
        for key in ('epochs', 'batch_size', 'discriminator_steps', 'decay_steps', 'save_every'):
            positive_int(key, getattr(self, key))
        if self.latent_size != 128:
            raise ValueError('The original generator requires latent_size=128.')
        if self.max_samples is not None:
            positive_int('max_samples', self.max_samples)
        if not 0 < self.test_fraction < 1:
            raise ValueError('test_fraction must be between zero and one.')
        for key in ('noise_std', 'learning_rate', 'decay_rate'):
            positive_number(key, getattr(self, key))
        if not math.isfinite(self.gradient_penalty_weight) or self.gradient_penalty_weight < 0:
            raise ValueError('gradient_penalty_weight must be finite and nonnegative.')
        validate_seed(self.seed)


@dataclass(frozen=True)
class PredictConfig:
    count: int = 1000
    batch_size: int = 50
    voxel_size: int = 64
    projection_num: int = 30
    save_voxel_files: bool = True
    save_stl_files: bool = True
    save_rough_voxel: bool = False
    save_projection_images: bool = False
    outlier_nb_points: int = 25
    outlier_radius: float = 3.0
    mesh_smooth_beta: float = 0.5
    threshold: float | None = 0.5
    seed: int | None = 42

    def validate(self):
        for key in ('count', 'batch_size', 'projection_num', 'outlier_nb_points'):
            positive_int(key, getattr(self, key))
        if self.voxel_size != 64:
            raise ValueError('This release supports the original 64-cubed model only.')
        positive_number('outlier_radius', self.outlier_radius)
        if not math.isfinite(self.mesh_smooth_beta) or not 0 <= self.mesh_smooth_beta <= 1:
            raise ValueError('mesh_smooth_beta must be between zero and one.')
        # Exposing another beta without propagating it to every mesh would be misleading.
        if self.mesh_smooth_beta != 0.5:
            raise ValueError('This faithful release fixes mesh_smooth_beta at the original 0.5.')
        if self.threshold is not None and not math.isfinite(self.threshold):
            raise ValueError('threshold must be a finite number or null (nonzero-to-Boolean).')
        for key in ('save_voxel_files', 'save_stl_files', 'save_rough_voxel', 'save_projection_images'):
            if type(getattr(self, key)) is not bool:
                raise ValueError(f'{key} must be a Boolean.')
        validate_seed(self.seed)


def positive_int(name, value):
    if type(value) is not int or value <= 0:
        raise ValueError(f'{name} must be a positive integer.')


def positive_number(name, value):
    if isinstance(value, bool) or not math.isfinite(value) or value <= 0:
        raise ValueError(f'{name} must be finite and positive.')


def validate_seed(seed):
    if seed is not None and (type(seed) is not int or not 0 <= seed < 2**32):
        raise ValueError('seed must be null or an integer in [0, 2**32).')


def load_config(cls, path=None, **overrides):
    payload = json.loads(Path(path).read_text(encoding='utf-8')) if path else {}
    if not isinstance(payload, dict):
        raise ValueError('Configuration must be a JSON object.')
    unknown = payload.keys() - {field.name for field in fields(cls)}
    if unknown:
        raise ValueError(f'Unknown configuration fields: {sorted(unknown)}')
    payload.update({key: value for key, value in overrides.items() if value is not None})
    config = cls(**payload)
    config.validate()
    return config


def save_config(config, path):
    Path(path).write_text(json.dumps(asdict(config), indent=2) + '\n', encoding='utf-8')
