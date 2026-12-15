"""Prediction entry point: python -m projectiongan.predict --help."""
import argparse
from pathlib import Path
from .config import PredictConfig, load_config


def main(argv=None):
    parser = argparse.ArgumentParser(description='Generate voxel particles and evaluate original shape descriptors.')
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--model', type=Path, help='One saved generator HDF5 file.')
    group.add_argument('--experiments', type=Path, help='Root containing E0_*, E1_*, ... experiments.')
    parser.add_argument('--output', type=Path, help='Required for one model; optional batch output root.')
    parser.add_argument('--model-relative-path', type=Path, default=Path('model/model_final.h5'))
    parser.add_argument('--config', type=Path)
    parser.add_argument('--count', type=int)
    parser.add_argument('--batch-size', type=int)
    parser.add_argument('--seed', type=int)
    args = parser.parse_args(argv)
    if args.model and args.output is None:
        parser.error('--output is required with --model')
    if args.model_relative_path.is_absolute() or '..' in args.model_relative_path.parts:
        parser.error('--model-relative-path must stay inside each experiment directory')
    config = load_config(PredictConfig, args.config, count=args.count,
                         batch_size=args.batch_size, seed=args.seed)
    from .pipeline import process_model
    from .outputs import get_experiment_dirs
    if args.model:
        process_model(args.model, args.output, config)
    else:
        experiments = get_experiment_dirs(args.experiments)
        if not experiments:
            raise FileNotFoundError(f'No E<number>_* experiment directories: {args.experiments}')
        for experiment in experiments:
            model = experiment / args.model_relative_path
            if not model.is_file():
                print(f'[Skip] Missing model: {model}')
                continue
            result = (args.output / experiment.name if args.output else
                      experiment / 'particle_eval_model_final')
            process_model(model, result, config)


if __name__ == '__main__':
    main()
