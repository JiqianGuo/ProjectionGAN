# ProjectionGAN

ProjectionGAN generates three-dimensional particle populations from distributions of two-dimensional particle silhouettes. The model uses a 3D generator, a shared 2D discriminator, and a differentiable dual-projection operator to learn particle morphology without 3D training targets.

This repository accompanies the publication:

**From silhouette to structure: ProjectionGAN with dual-projection adversarial learning for 3D particle morphology under single-view supervision**  
Kostas Giannis, Jiqian Guo, and Carsten Schilde  
*Advanced Engineering Informatics* (2026, published online)

[Read the paper on ScienceDirect](https://www.sciencedirect.com/science/article/pii/S1474034626012759) · [DOI: 10.1016/j.aei.2026.105583](https://doi.org/10.1016/j.aei.2026.105583)

The repository provides the model implementation, training and prediction workflows, a limestone example dataset, and particle morphology analysis tools. It focuses on the limestone example and does not include every dataset, experiment, or figure reported in the paper. Pretrained generator weights are not included.

## Installation

Use **Python 3.10**, **TensorFlow 2.10.1**, **Keras 2.10.0**, and **NumPy 1.23.5**. The compatible dependency versions are specified in [`pyproject.toml`](pyproject.toml). The pinned environment supports the legacy TensorFlow/Keras implementation and HDF5 model format; it is not an exact environment lockfile of all original experiments.

Clone or download the repository and run the following commands from its root directory.

**Linux:**

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e '.[train,predict]'
```

**Windows (PowerShell):**

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e '.[train,predict]'
```

For training only, install `.[train]`; for prediction and morphology evaluation only, install `.[predict]` using the same editable-install command. Do not independently upgrade to Keras 3 or NumPy 2 without checking compatibility.

A compatible NVIDIA GPU is recommended for full training. TensorFlow 2.10 GPU support depends on the operating system and CUDA installation; its tested build configuration uses CUDA 11.2 and cuDNN 8.1. See the [TensorFlow GPU build requirements](https://www.tensorflow.org/install/source#gpu). CPU execution is suitable for the included automated tests, but full 3D training can be computationally demanding.

## Training

Run the limestone training example from the repository root:

```bash
projectiongan-train --data data/limestone_2000.npy --output runs/limestone --config configs/train_limestone.json
```

The equivalent Python module entry point is `python -m projectiongan.train`.

### Input data

Training accepts a NumPy `.npy` array of shape `(N, 64, 64)` containing finite silhouette intensities normalized to `[-1, 1]`. The limestone example contains 2,000 binary silhouettes represented by `-1` and `1`. The training code uses unpaired silhouettes and does not require corresponding 3D particle volumes or registered multi-view images. It does not automatically rescale or augment the input images.

The limestone array and its checksum are documented in [`data/README.md`](data/README.md). Dataset provenance and redistribution terms are separate from the software license; the code license does not grant rights to the underlying particle data.

### Default configuration

The example settings are defined in [`configs/train_limestone.json`](configs/train_limestone.json).

| Parameter | Default |
| --- | ---: |
| Voxel resolution | 64 × 64 × 64 |
| Latent dimension | 128 |
| Maximum number of input silhouettes | 2,000 |
| Held-out fraction | 0.1 |
| Training epochs | 10,000 |
| Batch size | 100 |
| Discriminator updates per generator update | 1 |
| Gradient penalty weight | 10 |
| Optimizer | RMSprop |
| Initial learning rate | 0.0002 |
| Learning rate decay | Factor 0.9 every 400 optimizer steps (staircase) |
| Generator snapshot interval | 5 epochs |

Three independently shuffled 90/10 splits provide the unpaired real silhouettes for the three projection directions. For the 2,000-image example, each direction uses 1,800 training images. The batch size must divide the number of training images per direction exactly. Held-out silhouettes are used for visual monitoring rather than a validation loss.

To check the execution of the training workflow before a full run, use a separate output directory:

```bash
projectiongan-train --data data/limestone_2000.npy --output runs/smoke --config configs/train_limestone.json --epochs 1 --batch-size 10 --seed 42
```

This runs one epoch of the full architecture and does not assess convergence or generation quality.

### Training outputs

| Path within the output directory | Contents |
| --- | --- |
| `model/model_final.h5` | Generator saved after the last completed epoch |
| `model/model_0.h5`, `model/model_5.h5`, ... | Periodic generator snapshots with zero-based epoch indices |
| `test_plot/` | Generated silhouette previews and held-out reference images |
| `model_loss/`, `history.json` | Loss plots and numerical loss history |
| `config.json`, `metadata.json`, `environment.json` | Run settings, dataset checksum and software environment |
| `split_indices.npz` | Exact training and held-out indices for each projection direction |

Saved HDF5 files contain the generator. They can be used for prediction but do not constitute full GAN/optimizer checkpoints for exact training resumption. Use a new or empty output directory for each training run.

## Prediction and morphology evaluation

After training, or when a compatible saved generator is available, generate particles using:

```bash
projectiongan-predict --model runs/limestone/model/model_final.h5 --output outputs/limestone --config configs/predict_limestone.json
```

The equivalent Python module entry point is `python -m projectiongan.predict`. Prediction operates independently of the training dataset. It samples 128-dimensional Gaussian noise to generate new particles from the learned population distribution; it does not reconstruct a specific input silhouette.

By default, [`configs/predict_limestone.json`](configs/predict_limestone.json) requests 1,000 particles in batches of 50, with 30 random projections per particle. Generator outputs are converted to binary voxels using the strict threshold `value > 0.5`. Set `threshold` to JSON `null` in the prediction configuration to use the alternative nonzero-to-Boolean conversion instead. These two conversion rules are distinct.

For a small prediction run:

```bash
projectiongan-predict --model runs/limestone/model/model_final.h5 --output outputs/quick_check --config configs/predict_limestone.json --count 2 --batch-size 1
```

### Batch evaluation

To evaluate saved generators from multiple experiments:

```bash
projectiongan-predict --experiments runs/parameter_study --config configs/predict_limestone.json
```

Experiment directories must follow the `E<number>_*` naming convention (for example, `E0_default` and `E1_variant`). The command processes them in natural order, loads `model/model_final.h5` by default, and reports missing models. Use `--model-relative-path` to select another snapshot, or `--output` to specify a separate batch output root. Without a separate output root, results are written to `particle_eval_model_final/` within each experiment directory.

### Prediction outputs

| Path within the output directory | Contents |
| --- | --- |
| `voxels_uint8.npy` | Filtered binary voxel grids of shape `(N, 64, 64, 64)` |
| `noise_float32.npy` | Latent vectors associated with the generated particles |
| `particle_metrics.csv` | Particle IDs and eleven morphology descriptors |
| `summary_stats.csv` | Finite-value counts, mean, population standard deviation, minimum, and maximum |
| `vox/` | Filtered BINVOX files; unfiltered files are optional |
| `stl/` | Smoothed surface meshes where extraction and export succeed |
| `random_projection/` | Optional projection images |
| `metadata.json`, `environment.json` | Prediction settings, model checksum and software environment |
| `complete.json` | Run completion marker containing the model checksum and configuration |

The default voxel archive for 1,000 particles occupies approximately 250 MiB, excluding individual BINVOX and STL files. Undefined or failed morphology calculations are recorded as NaN. Use the finite-value counts in `summary_stats.csv` when interpreting the statistics.

A completion marker indicates completion of the pipeline, not the validity of every particle or successful export of every optional file. Existing results are skipped only when the model checksum and configuration match the completion marker and the required archive, summary and metadata files are present. Use a different output directory for a new configuration or an incomplete previous run.

## Model and evaluation details

- **Generator:** 128-dimensional latent input, dense and reshape layers, 3D transposed convolutions with batch normalization and LeakyReLU, and a final 3D convolution with ReLU. The output shape is `(64, 64, 64, 1)` per particle.
- **Discriminator:** a shared 2D convolutional network that evaluates 64 × 64 projections without a final sigmoid.
- **Dual projection:** voxel intensities are summed along each of three axes, transformed using `tanh(0.3 * sum)` and `tanh(8 * sum)`, rotated by 90 degrees and mapped to `[-1, 1]`.
- **Adversarial objective:** WGAN-GP with three real-view scores and six generated-view scores. Gradient penalty uses the high-gain projections and normally distributed interpolation coefficients.
- **Geometry:** Open3D radius outlier removal (25 points, radius 3 voxel units by default), marching-cubes surface extraction and Humphrey smoothing (`beta=0.5`).
- **Morphology:** five volumetric and six projection-derived descriptors, including aspect ratios, elongation, flatness, sphericity and convexity. See [metric definitions](docs/METRICS.md) for formulas and historical CSV column names.

Training previews use nonzero-to-Boolean conversion, independently of the prediction threshold. The original random rotation sampling, PCA-based extents and NaN handling are retained in morphology evaluation.

## Repository structure

| Path | Description |
| --- | --- |
| `src/projectiongan/models/` | Generator and discriminator architectures |
| `src/projectiongan/projections.py`, `src/projectiongan/wgan.py` | Differentiable projections and adversarial training |
| `src/projectiongan/train.py`, `src/projectiongan/callbacks.py`, `src/projectiongan/data.py` | Training, monitoring and data handling |
| `src/projectiongan/predict.py`, `src/projectiongan/pipeline.py` | Generation and batch evaluation |
| `src/projectiongan/geometry.py`, `src/projectiongan/metrics.py`, `src/projectiongan/outputs.py` | Geometry processing, morphology descriptors and output files |
| `src/projectiongan/config.py`, `src/projectiongan/provenance.py` | Configuration and reproducibility metadata |
| `src/projectiongan/vendor/` | Third-party BINVOX reader/writer |
| `configs/` | Example training and prediction configurations |
| `data/` | Limestone example and dataset documentation |
| `tests/` | Unit and smoke tests |
| `docs/` | Technical documentation and metric definitions |
| `.github/workflows/checks.yml` | GitHub Actions workflow |

## Testing and reproducibility

Run the automated checks from the repository root after installing both dependency extras:

```bash
python -m compileall -q src
python -m unittest discover -s tests -v
projectiongan-train --help
projectiongan-predict --help
```

The [GitHub Actions workflow](.github/workflows/checks.yml) installs the pinned dependencies on Python 3.10 and runs these checks in a CPU environment. The tests cover model shapes, projection values and gradients, small-model training (including single-sample batches), model loading, prediction outputs, geometry processing, and dataset integrity. Tests requiring unavailable optional dependencies can be skipped. These checks assess software functionality, not full training convergence or reproduction of every result in the paper.

Training has no fixed random seed by default; prediction uses seed 42. A seed can be specified with `--seed`. Prediction uses a shared random-number stream for noise and projection sampling, so changing the prediction batch size or the number of random projections can affect later samples even with the same seed. Numerical results may also vary between hardware and library versions. The recorded settings, split indices and checksums support reproducible comparisons.

## Citation

If you use ProjectionGAN in your research, please cite the accompanying paper:

Giannis, K., Guo, J., & Schilde, C. (2026). From silhouette to structure: ProjectionGAN with dual-projection adversarial learning for 3D particle morphology under single-view supervision. *Advanced Engineering Informatics*. https://doi.org/10.1016/j.aei.2026.105583

```bibtex
@article{giannis2026projectiongan,
  author  = {Giannis, Kostas and Guo, Jiqian and Schilde, Carsten},
  title   = {From silhouette to structure: {ProjectionGAN} with dual-projection adversarial learning for {3D} particle morphology under single-view supervision},
  journal = {Advanced Engineering Informatics},
  year    = {2026},
  doi     = {10.1016/j.aei.2026.105583},
  url     = {https://doi.org/10.1016/j.aei.2026.105583}
}
```

## License

The original project code is licensed under the GNU Affero General Public License, version 3 only (`AGPL-3.0-only`). See [`LICENSE.md`](LICENSE.md) for the full license text.

Bundled third-party components retain their original copyright and license terms. The BINVOX reader/writer is distributed under GPL-3.0-or-later; see [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md) and its [license text](src/projectiongan/vendor/COPYING). The software license does not automatically apply to training datasets or other third-party materials.
