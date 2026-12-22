from collections.abc import Mapping
import numpy as np

def same_parameter_tree(left, right):
    """Compare keys, sequence structure, shapes, dtypes and every parameter."""
    if isinstance(left, Mapping) or isinstance(right, Mapping):
        return isinstance(left, Mapping) and isinstance(right, Mapping) and (left.keys() == right.keys()) and all((same_parameter_tree(left[k], right[k]) for k in left))
    if isinstance(left, (tuple, list)) or isinstance(right, (tuple, list)):
        return type(left) is type(right) and len(left) == len(right) and all((same_parameter_tree(a, b) for a, b in zip(left, right)))
    if left is None or right is None:
        return left is right
    a, b = (np.asarray(left), np.asarray(right))
    return a.shape == b.shape and a.dtype == b.dtype and np.array_equal(a, b)
from functools import lru_cache
from pathlib import Path
import gzip, json, pickle

def read(path):
    try:
        return json.loads(Path(path).read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return None

@lru_cache(maxsize=512)
def _checkpoint_details(name, mtime_ns, size):
    import numpy as np
    path = Path(name)
    with gzip.open(path, 'rb') as f:
        value = pickle.load(f)
    config = read(path.parent / 'config.json') or {}

    def count(tree):
        if isinstance(tree, Mapping):
            return sum((count(v) for v in tree.values()))
        if isinstance(tree, (tuple, list)):
            return sum((count(v) for v in tree))
        array = np.asarray(tree)
        if not np.issubdtype(array.dtype, np.number) or not np.isfinite(array).all():
            raise ValueError('Invalid checkpoint parameter: ' + name)
        return int(array.size)
    parameters = count(value['params'])
    if int(value['network_step']) != int(value['updates']) + 1:
        raise ValueError('Checkpoint counter mismatch: ' + name)
    return dict(updates=int(value['updates']), seed=int(value['seed']), environment=value.get('environment', config.get('environment')), variant=value.get('variant', config.get('variant', 0)), method=value.get('method', config.get('method')), kind=value.get('kind', config.get('kind')), parameter_count=parameters)

def checkpoint_ready(path, expected=None):
    path = Path(path)
    try:
        stat = path.stat()
    except FileNotFoundError:
        return False
    details = _checkpoint_details(str(path), stat.st_mtime_ns, stat.st_size)
    if expected and any((details.get(k) != v for k, v in expected.items())):
        raise ValueError('Checkpoint binding mismatch: ' + str(path))
    return True
