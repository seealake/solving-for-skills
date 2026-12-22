"""Planning, rank-deficiency, precondition, noise, and Kitchen studies (Appendix D)."""
import os
from pathlib import Path

OGBENCH_DIR = Path(
    os.environ.get('OGBENCH_DATA_DIR', Path(__file__).resolve().parents[2] / 'datasets')
).expanduser()
