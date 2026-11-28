"""Evidence images must live under the project's runs/ or data/ (integrity.image_path), so test
temporary directories are created under runs/pytest unless --basetemp is given."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def pytest_configure(config):
    if not config.option.basetemp:
        (ROOT / "runs").mkdir(exist_ok=True)
        config.option.basetemp = str(ROOT / "runs/pytest")
