"""Batched generation and evaluation with auditable completion metadata."""
import json
import logging
from dataclasses import asdict
from pathlib import Path
import numpy as np
from numpy.lib.format import open_memmap
from .geometry import model_output_to_voxel, remove_radius_outlier_from_voxel, voxel_to_mesh, save_binvox_dense
from .metrics import compute_3d_metrics_from_voxel, compute_2d_metrics_from_voxel
from .outputs import ensure_dir, write_metrics_csv, write_summary_csv
from .provenance import sha256_file, write_environment



def infer_noise_shape(generator):
    input_shape = generator.input_shape
    if isinstance(input_shape, list):
        input_shape = input_shape[0]

    noise_shape = tuple(dim for dim in input_shape[1:] if dim is not None)
    if len(noise_shape) == 0:
        raise ValueError(f"Cannot infer generator input shape from {input_shape}")
    return noise_shape


def sample_noise(rng, batch_size, noise_shape):
    return rng.normal(0.0, 1.0, size=(batch_size,) + noise_shape).astype(np.float32)


def process_model(model_path, result_dir, config):
    from keras.models import load_model
    config.validate()
    model_path = Path(model_path).resolve()
    result_dir = Path(result_dir).resolve()
    exp_dir = model_path.parent.parent
    if not model_path.is_file():
        raise FileNotFoundError(model_path)
    metadata_config = asdict(config)
    signature = {'model_sha256': sha256_file(model_path), 'config': metadata_config}
    if result_dir.exists() and any(result_dir.iterdir()):
        marker = result_dir / 'complete.json'
        required = ('voxels_uint8.npy', 'noise_float32.npy', 'particle_metrics.csv',
                    'summary_stats.csv', 'metadata.json', 'environment.json')
        if (marker.is_file() and json.loads(marker.read_text()) == signature
                and all((result_dir / name).is_file() for name in required)):
            print(f'[Skip] Matching completed run: {result_dir}')
            return
        raise FileExistsError(f'Use a new output directory; existing run is incomplete or different: {result_dir}')
    metrics_csv = result_dir / 'particle_metrics.csv'
    vox_dir = result_dir / 'vox'
    stl_dir = result_dir / 'stl'
    proj_dir = result_dir / 'random_projection'
    ensure_dir(result_dir)
    if config.save_voxel_files:
        ensure_dir(vox_dir)
    if config.save_stl_files:
        ensure_dir(stl_dir)
    if config.save_projection_images:
        ensure_dir(proj_dir)
    print('\n' + '=' * 90)
    print(f'Experiment : {exp_dir.name}')
    print(f'Model path : {model_path}')
    print(f'Result dir : {result_dir}')
    print('=' * 90)
    generator = load_model(model_path, compile=False)
    noise_shape = infer_noise_shape(generator)
    if len(noise_shape) != 1 or noise_shape != (128,):
        raise ValueError(f'Expected one 128-dimensional latent input, got {generator.input_shape}.')
    if tuple(generator.output_shape[1:]) != (64, 64, 64, 1):
        raise ValueError(f'Expected (None, 64, 64, 64, 1) generator output, got {generator.output_shape}.')
    write_environment(result_dir / 'environment.json')
    rng = np.random.default_rng(config.seed)
    voxel_archive_path = result_dir / 'voxels_uint8.npy'
    noise_archive_path = result_dir / 'noise_float32.npy'
    voxel_archive = open_memmap(voxel_archive_path, mode='w+', dtype=np.uint8, shape=(config.count, config.voxel_size, config.voxel_size, config.voxel_size))
    noise_archive = open_memmap(noise_archive_path, mode='w+', dtype=np.float32, shape=(config.count,) + noise_shape)
    rows = []
    for batch_start in range(0, config.count, config.batch_size):
        batch_end = min(batch_start + config.batch_size, config.count)
        current_bs = batch_end - batch_start
        noise_batch = sample_noise(rng, current_bs, noise_shape)
        pred_batch = generator(noise_batch, training=False).numpy()
        for bi in range(current_bs):
            idx = batch_start + bi
            particle_id = idx + 1
            print(f'[{exp_dir.name}] Particle {particle_id}/{config.count}')
            noise_archive[idx] = noise_batch[bi]
            try:
                raw_vox = model_output_to_voxel(pred_batch[bi], threshold=config.threshold)
                if raw_vox.shape != (config.voxel_size, config.voxel_size, config.voxel_size):
                    raw_vox = np.squeeze(raw_vox)
                    if raw_vox.shape != (config.voxel_size, config.voxel_size, config.voxel_size):
                        raise ValueError(f'Unexpected voxel shape: {raw_vox.shape}')
                smooth_vox = remove_radius_outlier_from_voxel(raw_vox, nb_points=config.outlier_nb_points, radius=config.outlier_radius)
                voxel_archive[idx] = smooth_vox.astype(np.uint8)
                if config.save_voxel_files:
                    if config.save_rough_voxel:
                        rough_path = vox_dir / f'{particle_id:04d}.binvox'
                        save_binvox_dense(raw_vox, rough_path)
                    smooth_path = vox_dir / f'{particle_id:04d}_smo.binvox'
                    save_binvox_dense(smooth_vox, smooth_path)
                mesh = None
                if np.count_nonzero(smooth_vox) >= 10 or config.save_stl_files:
                    try:
                        mesh = voxel_to_mesh(smooth_vox)
                    except Exception:
                        mesh = None
                if config.save_stl_files and mesh is not None:
                    stl_path = stl_dir / f'{particle_id:04d}.stl'
                    try:
                        mesh.export(stl_path)
                    except Exception:
                        logging.getLogger(__name__).exception('STL export failed for particle %s', particle_id)
                metrics_3d = compute_3d_metrics_from_voxel(smooth_vox, mesh=mesh)
                metrics_2d = compute_2d_metrics_from_voxel(smooth_vox, size=config.voxel_size, projection_num=config.projection_num, rng=rng, save_projection_dir=str(proj_dir) if config.save_projection_images else None, particle_id=particle_id)
            except Exception as e:
                print(f'  Error on particle {particle_id}: {e}')
                metrics_3d = {'elongation': np.nan, 'aspect_ratio': np.nan, 'flatness': np.nan, 'sphericity': np.nan, 'convexity': np.nan}
                metrics_2d = {'sphericity_3d': np.nan, 'roundness_3d': np.nan, 'convexity_3d': np.nan, 'wl_aspect_ratio_3d': np.nan, 'tl_ratio': np.nan, 'tw_ratio': np.nan}
            row = {'particle_id': particle_id, **metrics_3d, **metrics_2d}
            rows.append(row)
        voxel_archive.flush()
        noise_archive.flush()
    write_metrics_csv(rows, metrics_csv)
    write_summary_csv(rows, result_dir / 'summary_stats.csv')
    metadata = {'experiment_name': exp_dir.name, 'model_path': str(model_path), 'predict_num': config.count, 'predict_batch_size': config.batch_size, 'voxel_size': config.voxel_size, 'projection_num': config.projection_num, 'voxel_threshold': config.threshold, 'outlier_nb_points': config.outlier_nb_points, 'outlier_radius': config.outlier_radius, 'mesh_smooth_beta': config.mesh_smooth_beta, 'noise_shape': list(noise_shape), 'voxel_archive_path': str(voxel_archive_path), 'noise_archive_path': str(noise_archive_path), 'metrics_csv': str(metrics_csv)}
    metadata['config'] = metadata_config
    metadata['model_sha256'] = signature['model_sha256']
    with open(result_dir / 'metadata.json', 'w', encoding='utf-8') as f:
        json.dump(metadata, f, indent=4)
    (result_dir / 'complete.json').write_text(json.dumps(signature, indent=2))
    print(f'[Done] {exp_dir.name}')
    print(f'Metrics CSV  : {metrics_csv}')
    print(f'Voxel archive: {voxel_archive_path}')
