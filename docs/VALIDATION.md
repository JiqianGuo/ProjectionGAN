# Validation status

Preparation date: 2026-11-03.

## Checks executed during this preparation

| Check | Result |
| --- | --- |
| Python syntax compilation of package and tests | Passed |
| JSON configurations and package metadata parsing | Passed |
| Training and prediction module `--help` commands | Passed |
| English code comments/docstrings outside the unchanged vendor plugin | Passed |
| Unit tests | 16 discovered: 10 passed, 6 explicitly skipped |
| Original training-array SHA-256 | Unchanged |
| Original third-party plugin SHA-256 | Unchanged |
| Direct function AST comparisons against supplied scripts | 23 identical executable ASTs |
| WGAN gradient-penalty body | Matches after excluding the removed singleton-batch squeeze |
| WGAN discriminator/generator update body | Matches after excluding input unpacking and normalizing config attributes to original global names |
| Wheel build using setuptools build backend | Passed; packaging check only |

The 23 identical ASTs include both full model factory functions, both
differentiable projection functions, both loss functions, the optimizer compile
method, threshold/BINVOX writing functions, eight projection metric helpers,
noise helpers, and CSV utilities. Exact records appear in
`structural_checks.json`; original file fingerprints appear in
`source_checksums.json`. AST comparisons ignore whitespace and comments.

The ten executed unit tests cover threshold semantics, configuration errors
and overrides, CLI import isolation, training-array format/checksum,
malformed-data rejection, vendor checksum, cubic BINVOX round-trip including
axis order, experiment sorting, and finite-value CSV summaries.

The preparation runtime is Python 3.12.14 with NumPy 2.3.5. Tests were executed
from source via `PYTHONPATH=src`, without installing the legacy research stack.
The wheel build does not establish installability of all optional dependencies
or support for Python 3.12: the package intentionally declares Python 3.10.
The bundled legacy reader's cubic round-trip passed in this runtime; the
proposed NumPy 1.23.5 pin targets the legacy alias and TensorFlow environment.
Non-cubic vendor behavior is outside the fixed 64-cubed release scope.

## Checks included but not executed here

TensorFlow, Keras, OpenCV, Feret, Open3D, Trimesh, and scikit-image are absent
from this preparation runtime. The following six optional tests are therefore
explicitly skipped, not reported as passing:

1. Projection values and differentiability in real TensorFlow.
2. Original network input/output shapes in real Keras.
3. Tiny-model training through Keras `fit`, including batch size one.
4. Radius filtering, smoothed mesh, and real-library 2D/3D descriptors.
5. Empty-geometry descriptor fallbacks.
6. HDF5 model reload, prediction archives/CSV, and completion-marker behavior
   using a small deterministic fixture model.

No full training, GPU validation, inference from a research checkpoint,
convergence comparison, or paper-level distribution reproduction was run.
No original pretrained checkpoint was provided.

## Validation to run in the research environment

Use Python 3.10 and install the declared extras. Run:

```bash
python -m unittest discover -s tests -v
projectiongan-train --data data/limestone_2000.npy --output runs/smoke --epochs 1 --seed 42
projectiongan-predict --model runs/smoke/model/model_final.h5 --output outputs/smoke --count 2 --batch-size 1
```

All optional tests should execute rather than skip. The one-epoch run exercises
the original large architecture but does not establish model quality. Then use
a full trained generator and the original environment/settings to compare
shape distributions and finite metric counts. The saved seed, split indices,
configuration, checksums, and environment metadata support that comparison.
The supplied CI configuration has not been executed on GitHub during this task.
