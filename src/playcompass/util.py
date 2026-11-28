import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path
import yaml

ROOT = Path(os.environ.get("PLAYCOMPASS_ROOT", Path(__file__).resolve().parents[2])).resolve()

def now():
    return datetime.now(timezone.utc).isoformat()

def read_json(path):
    return json.loads(Path(path).read_text())

def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".partial")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")
    tmp.replace(path)

def append_json(path, data):
    with Path(path).open("a") as f:
        f.write(json.dumps(data, ensure_ascii=False) + "\n")

def digest(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True, ensure_ascii=False).encode()).hexdigest()

def contained(root, relative):
    root = Path(root).resolve()
    p = (root / relative).resolve()
    if Path(relative).is_absolute() or p == root or not p.is_relative_to(root):
        raise ValueError("Path escapes allowed root")
    return p

def config(path=None):
    env = ROOT / ".env"
    if env.exists():
        for line in env.read_text().splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                key, value = line.split("=", 1)
                if key.startswith("PLAYCOMPASS_"):
                    os.environ.setdefault(key, value.strip().strip("'").strip('"'))
    return yaml.safe_load(Path(path or ROOT / "configs/default.yaml").read_text())

def new_run(kind, name):
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    path = ROOT / "runs" / f"{stamp}_{kind}_{name}"
    path.mkdir(parents=True)
    return path
