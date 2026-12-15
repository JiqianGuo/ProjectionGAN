"""Small provenance helpers without machine-learning dependencies."""
import hashlib
import importlib.metadata
import json
import platform
from pathlib import Path


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def environment():
    versions = {'python': platform.python_version(), 'platform': platform.platform()}
    for name in ('projectiongan', 'tensorflow', 'keras', 'numpy', 'scikit-learn',
                 'matplotlib', 'opencv-python-headless', 'feret', 'open3d', 'trimesh', 'scikit-image'):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def write_environment(path):
    Path(path).write_text(json.dumps(environment(), indent=2) + '\n', encoding='utf-8')
