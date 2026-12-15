"""Training entry point: python -m projectiongan.train --help."""
import argparse
import json
from pathlib import Path
from .config import TrainConfig, load_config, save_config


def main(argv=None):
    parser = argparse.ArgumentParser(description='Train the original ProjectionGAN on 64x64 silhouettes.')
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--config', type=Path)
    parser.add_argument('--epochs', type=int)
    parser.add_argument('--batch-size', type=int)
    parser.add_argument('--seed', type=int)
    args = parser.parse_args(argv)
    config = load_config(TrainConfig, args.config, epochs=args.epochs,
                         batch_size=args.batch_size, seed=args.seed)
    run_training(args.data, args.output, config)


def run_training(dataset_path, output, config):
    import os
    os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')
    import matplotlib
    matplotlib.use('Agg')
    import keras
    import numpy as np
    import tensorflow as tf
    from matplotlib import pyplot as plt
    from .callbacks import GANMonitor
    from .data import load_silhouettes, split_silhouettes
    from .models.generator import set_generator_64
    from .models.discriminator import set_discriminator_64
    from .provenance import sha256_file, write_environment
    from .wgan import WGanGP, discriminator_loss, generator_loss

    config.validate()
    output = Path(output).resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f'Use a new training output directory: {output}')
    if config.seed is not None:
        keras.utils.set_random_seed(config.seed)
    images = load_silhouettes(dataset_path, config.max_samples)
    train_images, test_images, splits = split_silhouettes(images, config.test_fraction)
    # Preserve original full-batch behavior; do not silently drop or repeat samples.
    if len(train_images[0]) % config.batch_size:
        raise ValueError(f'Training samples ({len(train_images[0])}) must be divisible by batch_size ({config.batch_size}).')
    for folder in ('test_plot', 'model', 'model_loss'):
        (output / folder).mkdir(parents=True, exist_ok=True)
    save_config(config, output / 'config.json')
    write_environment(output / 'environment.json')
    np.savez(output / 'split_indices.npz', **{
        f'{axis}_{part}': indices[index]
        for axis, indices in zip('xyz', splits)
        for index, part in enumerate(('train', 'test'))
    })
    metadata = {'dataset': str(Path(dataset_path).resolve()),
                'dataset_sha256': sha256_file(dataset_path),
                'sample_count': len(images), 'train_count_per_axis': len(train_images[0]),
                'test_count_per_axis': len(test_images[0]), 'tensorflow': tf.__version__,
                'gpu_devices': [device.name for device in tf.config.list_physical_devices('GPU')]}
    (output / 'metadata.json').write_text(json.dumps(metadata, indent=2) + '\n')
    print(f'TensorFlow {tf.__version__}; GPUs: {metadata["gpu_devices"]}')
    gan = WGanGP(set_discriminator_64(), set_generator_64(),
                 discriminator_extra_steps=config.discriminator_steps,
                 gp_w=config.gradient_penalty_weight, latent_size=config.latent_size,
                 noise_dev=config.noise_std)
    def optimizer():
        schedule = keras.optimizers.schedules.ExponentialDecay(
            config.learning_rate, decay_steps=config.decay_steps,
            decay_rate=config.decay_rate, staircase=True)
        return keras.optimizers.RMSprop(learning_rate=schedule)
    gan.compile_gan(d_optimizer=optimizer(), g_optimizer=optimizer(),
                    d_loss_fn=discriminator_loss, g_loss_fn=generator_loss)
    tensors = [tf.cast(tf.expand_dims(view, -1), tf.float32) for view in train_images]
    history = gan.fit(x=tensors, batch_size=config.batch_size, epochs=config.epochs,
                      callbacks=[GANMonitor(output, test_images, config)])
    # This final generator closes the old train/predict filename mismatch.
    gan.generator.save(output / 'model' / 'model_final.h5')
    values = {key: [float(value) for value in seq] for key, seq in history.history.items()}
    (output / 'history.json').write_text(json.dumps(values, indent=2) + '\n')
    for key, seq in values.items():
        figure, axis = plt.subplots()
        axis.plot(seq)
        axis.set(title=key, xlabel='Epoch', ylabel=key)
        axis.grid(visible=True)
        figure.savefig(output / 'model_loss' / f'{key}.png')
        plt.close(figure)
    print(f'Training finished: {output / "model/model_final.h5"}')


if __name__ == '__main__':
    main()
