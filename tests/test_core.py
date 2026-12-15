"""Fast file/configuration tests without TensorFlow or geometry dependencies."""
import csv
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import numpy as np
from projectiongan.config import TrainConfig, PredictConfig, load_config, save_config
from projectiongan.data import load_silhouettes, unpack_training_views
from projectiongan.geometry import model_output_to_voxel, save_binvox_dense
from projectiongan.outputs import get_experiment_dirs, write_metrics_csv, write_summary_csv
from projectiongan.provenance import sha256_file
from projectiongan.vendor import binvox_rw


ROOT = Path(__file__).resolve().parents[1]


class CoreTests(unittest.TestCase):
    def test_threshold_and_nonzero_rules_are_distinct(self):
        array = np.array([0.0, 0.01, 0.5, 0.51, 2.0]).reshape(1, 1, 5, 1)
        np.testing.assert_array_equal(model_output_to_voxel(array), [False, False, False, True, True])
        np.testing.assert_array_equal(model_output_to_voxel(array, None), [False, True, True, True, True])

    def test_configuration_rejects_typo_and_invalid_values(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'config.json'
            path.write_text('{"epohs": 1}')
            with self.assertRaisesRegex(ValueError, 'Unknown'):
                load_config(TrainConfig, path)
        for config in (TrainConfig(batch_size=0), TrainConfig(latent_size=64),
                       PredictConfig(count=-1), PredictConfig(projection_num=0),
                       PredictConfig(threshold=float('nan')), PredictConfig(seed=-1)):
            with self.assertRaises(ValueError):
                config.validate()

    def test_configuration_roundtrip_and_override(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'config.json'
            save_config(TrainConfig(), path)
            config = load_config(TrainConfig, path, epochs=1)
            self.assertEqual(config.epochs, 1)
            self.assertEqual(config.batch_size, 100)
            save_config(PredictConfig(threshold=None), path)
            self.assertIsNone(load_config(PredictConfig, path).threshold)

    def test_cli_help_does_not_import_optional_dependencies(self):
        for module in ('projectiongan.train', 'projectiongan.predict'):
            result = subprocess.run([sys.executable, '-m', module, '--help'], capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn('--config', result.stdout)

    def test_dataset_bytes_and_format(self):
        path = ROOT / 'data/limestone_2000.npy'
        expected = json.loads((ROOT / 'docs/source_checksums.json').read_text())
        self.assertEqual(sha256_file(path), expected['limestone_2000.npy'])
        images = load_silhouettes(path)
        self.assertEqual(images.shape, (2000, 64, 64))
        self.assertEqual(images.dtype, np.float64)
        np.testing.assert_array_equal(np.unique(images), [-1.0, 1.0])

    def test_unpack_training_views_preserves_order_and_batch(self):
        for size in (1, 3):
            views = tuple(np.full((size, 2, 2, 1), axis) for axis in range(3))
            labels, weights = object(), object()
            for batch in (views, list(views), (views,), (list(views),),
                          (views, labels), (views, labels, weights)):
                with self.subTest(size=size, wrapped=batch is not views):
                    result = unpack_training_views(batch)
                    self.assertEqual(len(result), 3)
                    for actual, expected in zip(result, views):
                        self.assertIs(actual, expected)
                        self.assertEqual(actual.shape, (size, 2, 2, 1))

    def test_unpack_training_views_rejects_malformed_batches(self):
        for batch in (None, (), (object(),), (object(), object()),
                      ((object(), object()),), ((object(),) * 4,),
                      (object(),) * 4):
            with self.subTest(batch=batch):
                with self.assertRaisesRegex(ValueError, 'three training views'):
                    unpack_training_views(batch)

    def test_dataset_rejects_unscaled_or_wrong_shapes(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'bad.npy'
            for array in (np.zeros((2, 32, 32)), np.full((2, 64, 64), 255),
                          np.full((2, 64, 64), np.nan)):
                np.save(path, array)
                with self.assertRaises(ValueError):
                    load_silhouettes(path)

    def test_vendor_bytes_unchanged(self):
        expected = json.loads((ROOT / 'docs/source_checksums.json').read_text())
        self.assertEqual(sha256_file(Path(binvox_rw.__file__)), expected['binvox_rw.py'])

    def test_binvox_axis_order_and_run_lengths(self):
        # The dense vendor reader uses built-in bool, not the legacy np.bool alias.
        volume = np.zeros((16, 16, 16), dtype=bool)
        volume[1:11, 2:12, 3:13] = True
        volume[1, 2, 3] = False
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'particle.binvox'
            save_binvox_dense(volume, path)
            with path.open('rb') as stream:
                loaded = binvox_rw.read_as_3d_array(stream)
            np.testing.assert_array_equal(loaded.data, volume)

    def test_experiment_order_and_pattern(self):
        with tempfile.TemporaryDirectory() as tmp:
            for name in ('E10_test', 'E2_test', 'E0_test', 'E1', 'other'):
                (Path(tmp) / name).mkdir()
            self.assertEqual([p.name for p in get_experiment_dirs(tmp)], ['E0_test', 'E2_test', 'E10_test'])

    def test_csv_preserves_nan_and_summary_counts(self):
        fields = ('elongation', 'aspect_ratio', 'flatness', 'sphericity', 'convexity',
                  'sphericity_3d', 'roundness_3d', 'convexity_3d', 'wl_aspect_ratio_3d', 'tl_ratio', 'tw_ratio')
        rows = [dict(particle_id=i + 1, **{key: value for key in fields})
                for i, value in enumerate((0.5, float('nan'), 1.0))]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'metrics.csv'
            write_metrics_csv(rows, path)
            with path.open() as stream:
                self.assertEqual(len(list(csv.DictReader(stream))), 3)
            write_summary_csv(rows, path)
            with path.open() as stream:
                summaries = list(csv.DictReader(stream))
            self.assertEqual(len(summaries), 11)
            self.assertEqual(summaries[0]['count_valid'], '2')
            self.assertAlmostEqual(float(summaries[0]['mean']), 0.75)
            self.assertAlmostEqual(float(summaries[0]['std']), 0.25)


if __name__ == '__main__':
    unittest.main()
