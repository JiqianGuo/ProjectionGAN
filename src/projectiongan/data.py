"""Load normalized silhouettes, reproduce splits, and unpack training views."""
import numpy as np


def load_silhouettes(path, max_samples=2000):
    images = np.load(path, allow_pickle=False, mmap_mode='r')
    if images.ndim != 3 or images.shape[1:] != (64, 64):
        raise ValueError(f'Expected (N, 64, 64) normalized silhouettes, got {images.shape}.')
    if max_samples is not None:
        images = images[:max_samples]
    if len(images) < 2:
        raise ValueError('At least two silhouettes are required.')
    if not np.isfinite(images).all() or images.min() < -1 or images.max() > 1:
        raise ValueError('Expected finite values already normalized to [-1, 1].')
    # Match the original float64 conversion; TensorFlow later casts to float32.
    return np.array(images, dtype=float)


def split_silhouettes(images, test_fraction=0.1):
    from sklearn.model_selection import train_test_split
    # These are unpaired views, not three registered images of the same particle.
    splits = [train_test_split(np.arange(len(images)), test_size=test_fraction, shuffle=True)
              for _ in range(3)]
    train = tuple(images[indices[0]] for indices in splits)
    test = tuple(images[indices[1]] for indices in splits)
    return train, test, splits


def unpack_training_views(data):
    """Extract the three unpaired views from a Keras training batch.

    Keras 2.10 wraps multi-input ``fit(x=views)`` as ``(views,)``.
    Also accept direct view triplets and the standard wrapped (x, y[, weight])
    forms. As in the original GAN, only x is used; labels and weights are not
    part of the adversarial objective. Do not modify, stack or squeeze views.
    """
    if isinstance(data, (tuple, list)) and 1 <= len(data) <= 3:
        if isinstance(data[0], (tuple, list)):
            data = data[0]
    if (not isinstance(data, (tuple, list)) or len(data) != 3
            or any(isinstance(view, (tuple, list)) for view in data)):
        raise ValueError('Expected three training views (x, y, z).')
    return tuple(data)
