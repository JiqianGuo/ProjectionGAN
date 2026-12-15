# Refactoring scope and behavior

## Mapping from the research scripts

| Original file | Refactored location |
| --- | --- |
| `generator_64.py` | `models/generator.py` |
| `discriminator_64.py` | `models/discriminator.py` |
| `train_one2many_64.py` | `train.py`, `wgan.py`, `projections.py`, `callbacks.py`, `data.py` |
| `predict_measure_auto.py` | `predict.py`, `pipeline.py`, `geometry.py`, `metrics.py`, `outputs.py` |
| `binvox_rw.py` | `vendor/binvox_rw.py`, byte-for-byte unchanged |
| `limestone_2000.npy` | `data/limestone_2000.npy`, byte-for-byte unchanged |

## Structural and operational changes

- Importing a module no longer launches training.
- JSON configuration and independent command-line interfaces replace machine-
  specific global paths and settings.
- Training explicitly saves the final generator as `model_final.h5`, closing
  the old prediction filename mismatch. Periodic snapshots retain zero-based
  epoch numbering and original five-epoch cadence.
- Training history uses portable JSON instead of pickle. Plots stay under the
  run directory and Matplotlib figures are closed after saving.
- Dataset validation rejects incorrect shapes, out-of-range/nonfinite values,
  and batches that would violate the original full-batch assumption.
- `train_step` explicitly unpacks Keras's input tuple and obtains batch size
  from the data rather than a module global. Gradient penalty retains the
  batch axis for batch size one; the original special-case squeeze would
  otherwise remove it. These are data-interface fixes, not objective changes.
- Train/test indices and dataset checksum are recorded. There are still three
  independent image-level splits. Particle-level grouped splitting is not
  substituted because the supplied array has no particle identity metadata.
- A successful prediction pipeline reuses its smoothed mesh for STL export
  and 3D metrics instead of extracting the same mesh twice. Point-cloud,
  smoothing, projection, and descriptor formulas remain unchanged.
- Prediction stores model checksum, resolved configuration, and environment
  information. It writes a completion marker last and avoids treating an old
  CSV alone as proof of a matching completed run.
- Existing populated output directories are not silently overwritten; use a
  fresh directory for different settings or an interrupted run.
- Some formerly swallowed geometry/export failures are logged. The original
  NaN/empty-grid fallbacks remain; results are not silently resampled.
- Unused imports and inactive commented-out architecture experiments are
  removed. New comments/docstrings are English. The third-party file is exempt
  from cleanup and remains unchanged.

## Deliberately unchanged scientific choices

The two network architectures, fixed 64-cubed resolution, 128-dimensional
standard Gaussian latent input, ReLU generator output, both tanh projection
gains, single shared discriminator, score averages, gradient-penalty formula
and normally distributed interpolation coefficient, optimizer type/schedules,
independent view splits, default training duration, threshold rules, radius
filter, mesh smoothing, two-angle orientation sampling, shared prediction RNG,
descriptor definitions, historical column names, and finite-value summaries
are retained. `wgan.py` retains the original last-discriminator-step loss
reporting rather than introducing an average over discriminator updates.

Neither exact numerical training-trajectory equivalence nor reproduction of
paper-level performance is asserted. The original environment was not fully
specified and no pretrained generator was supplied. The additional final
model export changes which end-of-training snapshot can be evaluated; an old
numbered checkpoint can still be selected explicitly.
