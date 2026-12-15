# ProjectionGAN

Generate 3D particle populations from 2D silhouette distributions using one
3D generator, one shared 2D discriminator, and dual differentiable projections.
This repository contains the limestone example accompanying:

**From silhouette to structure: ProjectionGAN with Dual-Projection Adversarial
Learning for 3D particle morphology under single-view supervision**  
Kostas Giannis, Jiqian Guo, and Carsten Schilde, iPAT, TU Braunschweig.

This is a preparation for public release, based on the supplied research
scripts. It implements the limestone training and generation/evaluation paths;
it does not include every experiment, comparison, or figure in the manuscript.
No pretrained model is included.

## Installation

Use **Python 3.10**, with **TensorFlow 2.10.1 / Keras 2.10.0**. Preserve this
legacy environment for the supplied HDF5 models. The other pinned versions in
`pyproject.toml` are a proposed compatibility environment, not a recovered
freeze of the original experiment. See [validation status](docs/VALIDATION.md).

From the repository root:

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e '.[train,predict]'
```

For training only, use `-e '.[train]'`; for prediction/evaluation only, use
`-e '.[predict]'`. On Windows, activate with `.venv\Scripts\Activate.ps1`
in PowerShell. GPU setup is platform-specific; TensorFlow's tested build
table lists CUDA 11.2 and cuDNN 8.1 for the 2.10 line:
<https://www.tensorflow.org/install/source#gpu>.

The vendor reader uses a legacy NumPy alias; keep the NumPy 1.23.5 pin.
Do not independently upgrade to Keras 3 or NumPy 2 for this release.

## Train

```bash
projectiongan-train --data data/limestone_2000.npy \
  --output runs/limestone --config configs/train_limestone.json
```

Equivalent module invocation: `python -m projectiongan.train ...`.
All input images must have shape `(N, 64, 64)` and finite values already
normalized to `[-1, 1]`. The included array uses exactly `{-1, 1}`. No automatic
renormalization, augmentation, or 3D supervision is added.

Defaults preserve the original run: 2,000 images, three independent shuffled
90/10 splits, 10,000 epochs, batch size 100, one discriminator update per
generator update, gradient-penalty weight 10, and standard Gaussian noise of
length 128. Each optimizer is RMSprop with initial learning rate 0.0002 and
staircase decay by 0.9 every 400 optimizer steps. Each axis uses 1,800 training
images; the code requires full batches and never silently discards samples.
The held-out images supply visual references; they are not a validation loss.

For a short **execution smoke check**, use a fresh output directory:

```bash
projectiongan-train --data data/limestone_2000.npy \
  --output runs/smoke --config configs/train_limestone.json --epochs 1 --seed 42
```

This still uses the original large 3D architecture and is not a convergence test.
Batch size affects GPU memory; choose a divisor of 1,800 when reducing it.

Training saves `config.json`, `metadata.json`, `environment.json`, exact split
indices, JSON loss history, projection previews, loss plots, and:

| Model file | Meaning |
| --- | --- |
| `model/model_0.h5`, `model/model_5.h5`, ... | Periodic generator snapshots; zero-based epoch names retained |
| `model/model_final.h5` | Generator after the last completed epoch, ready for prediction |

These are **generator exports**, not full GAN/optimizer checkpoints. Exact
training resume is not implemented. Output directories must be new or empty.

## Predict and measure

```bash
projectiongan-predict --model runs/limestone/model/model_final.h5 \
  --output outputs/limestone --config configs/predict_limestone.json
```

Prediction is independent of training and does not load the training data.
It takes Gaussian noise, not a particle image, and samples the learned
population distribution. By default it generates 1,000 particles in batches
of 50, applies the original radius-outlier filter, and measures 30 random
projections per particle.

To evaluate the original parameter-study folder layout:

```bash
projectiongan-predict --experiments runs/parameter_study \
  --config configs/predict_limestone.json
```

This scans directories matching `E<number>_*`, such as `E0_default` and
`E1_variant`, in natural order, using `model/model_final.h5` in each one.
Missing models are reported and skipped. Use `--model-relative-path
model/model_995.h5` to evaluate an earlier snapshot. An optional `--output`
specifies a separate batch output root; otherwise results go to each
experiment's `particle_eval_model_final` subdirectory.

| Output | Contents |
| --- | --- |
| `voxels_uint8.npy` | Filtered binary particles, `(N, 64, 64, 64)` |
| `noise_float32.npy` | Corresponding latent vectors |
| `particle_metrics.csv` | Original eleven descriptors plus particle ID |
| `summary_stats.csv` | Finite-value count, mean, population standard deviation, minimum, maximum |
| `metadata.json`, `environment.json` | Parameters, model checksum, and installed versions |
| `vox/` | Filtered BINVOX files; raw BINVOX optional |
| `stl/` | Smoothed surface meshes where extraction succeeds |
| `random_projection/` | Optional projection PNGs |
| `complete.json` | Written after the run's required outputs have been produced |

1,000 filtered uint8 grids occupy about 250 MiB before BINVOX/STL files.
Failed or degenerate geometry retains the original NaN metric behavior;
finite counts in `summary_stats.csv` show how many values contributed.
Completion means the pipeline finished, not that every particle is valid.
Existing runs are skipped only when the model checksum and configuration
match a completion marker and required summary/archive files are present.
An incomplete or different run requires a new output directory.

## Scientific behavior retained

- Generator: original 128-dimensional input, dense/reshape and 3D transpose
  convolution stack, BatchNormalization, LeakyReLU, and final ReLU.
- Discriminator: the original shared 2D convolutional network, without sigmoid.
- Projection: sum over each voxel axis, apply `tanh(0.3 * sum)` or
  `tanh(8 * sum)`, rotate by 90 degrees, then map to `[-1, 1]`.
- Loss: mean of three real-view scores and six generated-view scores;
  gradient penalty uses the high-gain projections and normally distributed
  interpolation coefficients, as in the supplied code.
- Training previews: nonzero-to-Boolean conversion. Prediction: strict
  `value > 0.5` by default. Set prediction `threshold` to JSON `null` only
  when explicitly intending the original nonzero conversion option.
- Filtering: Open3D radius outlier removal (`nb_points=25`, `radius=3.0`).
  Meshing: marching cubes and Humphrey smoothing (`beta=0.5`).
- Metric formulas and historical CSV names are preserved. For example,
  `sphericity` is a volumetric mesh descriptor; `sphericity_3d` is the legacy
  name for a descriptor derived from multiple **2D silhouettes**.

The original rotation sampling, clipping to the 64-cubed domain, shared
noise/projection RNG stream, PCA-based extents, and NaN handling are retained.
Consequently changing prediction batch size or projection count can change
later noise samples even with the same seed. The seed does not guarantee
bitwise-identical results across GPUs or library versions. Training seed is
unset by default, as in the original script; prediction seed remains 42.

See [metric definitions](docs/METRICS.md) and the
[refactoring notes](docs/REFACTORING.md) for details and limits.

## Repository layout

| Location | Responsibility |
| --- | --- |
| `src/projectiongan/models/` | Generator and discriminator architectures |
| `src/projectiongan/projections.py`, `wgan.py` | Differentiable projections and adversarial updates |
| `src/projectiongan/train.py`, `callbacks.py`, `data.py` | Training entry, monitoring, and data loading |
| `src/projectiongan/predict.py`, `pipeline.py` | Independent single-model and batch prediction |
| `src/projectiongan/geometry.py`, `metrics.py`, `outputs.py` | Postprocessing and evaluation |
| `src/projectiongan/config.py`, `provenance.py` | Configuration and run metadata |
| `src/projectiongan/vendor/` | Unmodified third-party BINVOX plugin and its license |
| `configs/`, `data/`, `tests/`, `docs/` | Example settings, training data, checks, and documentation |

## Checks

```bash
python -m unittest discover -s tests -v
projectiongan-train --help
projectiongan-predict --help
```

Tests requiring optional dependencies are explicitly skipped if unavailable.
The included CI uses Python 3.10 and the pinned dependencies to run the tests;
it does not train to convergence. See `docs/VALIDATION.md` for what was actually
verified during this preparation.

## Publication details to finish

Before public release, the authors should select a code license accounting
for the bundled GPL-3.0-or-later plugin, document the data redistribution terms
and exact source citation, and add the final paper DOI/citation when available.
See `LICENSE.md`, `THIRD_PARTY_NOTICES.md`, and `data/README.md`. No DOI,
repository URL, dataset permission, or pretrained checkpoint is invented here.
