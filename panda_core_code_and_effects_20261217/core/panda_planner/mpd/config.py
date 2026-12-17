from __future__ import annotations
import copy
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "resources"

def merge(a, b):
    out = copy.deepcopy(a)
    for k, v in b.items():
        out[k] = merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else copy.deepcopy(v)
    return out

def load_config(path):
    path = Path(path).resolve()
    value = json.loads(path.read_text())
    parent = value.pop("inherits", None)
    return merge(load_config(path.parent / parent), value) if parent else value

def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")

def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()

def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()

def control_counts(cfg, scene):
    # The author's horizon alignment: remove five endpoint copies, align to 8.
    desired = cfg["trajectory"]["desired_control_points"][scene]
    learnable = ((desired - 5 + 7) // 8) * 8
    return learnable + 5, learnable
