# Third-party code

## binvox-rw-py

- File: `src/projectiongan/vendor/binvox_rw.py`
- Copyright notice: Copyright (C) 2012 Daniel Maturana
- Declared license: GNU General Public License, version 3 or later
- Upstream: <https://github.com/dimatura/binvox-rw-py>
- Bundled copy: exactly the user-supplied file, including its existing Python 3
  write adaptation; this refactoring does not edit it.
- License text: `src/projectiongan/vendor/COPYING`
- SHA-256: `d5715d5a31176d58962c2656f3e06e965af599e71fc6c929854f6ac7b6609de5`

The bundled reader uses `np.bool`, so the proposed environment retains NumPy
1.23.5. No global NumPy monkey patch is applied. Review the third-party license
when choosing the repository license; do not label the entire bundle MIT by default.
