"""Optional real-library geometry checks on a synthetic solid voxel cuboid."""
import importlib.util
import tempfile
from pathlib import Path
import unittest
import numpy as np


AVAILABLE = all(importlib.util.find_spec(name) for name in ('cv2', 'feret', 'trimesh', 'open3d', 'skimage'))


@unittest.skipUnless(AVAILABLE, 'Optional geometry dependencies are not installed.')
class GeometryTests(unittest.TestCase):
    def test_filter_mesh_and_descriptors(self):
        from projectiongan.geometry import remove_radius_outlier_from_voxel, voxel_to_mesh
        from projectiongan.metrics import compute_3d_metrics_from_voxel, compute_2d_metrics_from_voxel
        volume = np.zeros((64, 64, 64), dtype=bool)
        volume[20:44, 24:40, 28:36] = True
        volume[2, 2, 2] = True
        filtered = remove_radius_outlier_from_voxel(volume)
        self.assertFalse(filtered[2, 2, 2])
        self.assertTrue(filtered.any())
        mesh = voxel_to_mesh(filtered)
        values = compute_3d_metrics_from_voxel(filtered, mesh=mesh)
        self.assertTrue(all(np.isfinite(value) for value in values.values()))
        self.assertGreater(values['aspect_ratio'], 0)
        self.assertLessEqual(values['aspect_ratio'], values['elongation'])
        projected = compute_2d_metrics_from_voxel(filtered, projection_num=5, rng=np.random.default_rng(42))
        self.assertTrue(all(np.isfinite(value) for value in projected.values()))
        with tempfile.TemporaryDirectory() as tmp:
            mesh.export(Path(tmp) / 'particle.stl')
            self.assertGreater((Path(tmp) / 'particle.stl').stat().st_size, 0)

    def test_empty_particle_has_nan_descriptors(self):
        from projectiongan.metrics import compute_3d_metrics_from_voxel, compute_2d_metrics_from_voxel
        volume = np.zeros((64, 64, 64), dtype=bool)
        for result in (compute_3d_metrics_from_voxel(volume),
                       compute_2d_metrics_from_voxel(volume, projection_num=1)):
            self.assertTrue(all(np.isnan(value) for value in result.values()))

    @unittest.skipUnless(importlib.util.find_spec('tensorflow'), 'TensorFlow is not installed.')
    def test_saved_model_prediction_archives_and_completion(self):
        import keras
        import csv
        from projectiongan.config import PredictConfig
        from projectiongan.pipeline import process_model
        keras.backend.clear_session()
        latent = keras.Input((128,))
        # A tiny deterministic fixture model tests file plumbing, not research fidelity.
        coarse = keras.layers.Dense(64, kernel_initializer='zeros', bias_initializer='zeros')(latent)
        volume = keras.layers.Reshape((4, 4, 4, 1))(coarse)
        volume = keras.layers.UpSampling3D(size=16)(volume)
        generator = keras.Model(latent, volume)
        bias = np.zeros((4, 4, 4, 1), dtype=np.float32)
        bias[1:3, 1:3, 1:3, :] = 1
        generator.layers[1].set_weights([np.zeros((128, 64), dtype=np.float32), bias.ravel()])
        config = PredictConfig(count=2, batch_size=1, projection_num=3,
                               save_voxel_files=False, save_stl_files=False)
        with tempfile.TemporaryDirectory() as tmp:
            model = Path(tmp) / 'model.h5'
            output = Path(tmp) / 'prediction'
            generator.save(model)
            process_model(model, output, config)
            self.assertEqual(np.load(output / 'voxels_uint8.npy').shape, (2, 64, 64, 64))
            self.assertEqual(np.load(output / 'noise_float32.npy').shape, (2, 128))
            with (output / 'particle_metrics.csv').open() as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), 2)
            self.assertTrue(np.isfinite(float(rows[0]['sphericity'])))
            marker = output / 'complete.json'
            before = marker.stat().st_mtime_ns
            process_model(model, output, config)
            self.assertEqual(marker.stat().st_mtime_ns, before)
            (output / 'summary_stats.csv').unlink()
            with self.assertRaises(FileExistsError):
                process_model(model, output, config)
        keras.backend.clear_session()


if __name__ == '__main__':
    unittest.main()
