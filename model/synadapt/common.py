"""Core utilities: deterministic seeding, atomic JSON I/O, SHA256 sealing & verification."""
import hashlib
import json
import os
import random
from pathlib import Path
from typing import Any, Iterable

import numpy as np


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def digest(obj: Any) -> str:
    payload = json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def read_json(path: Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path: Path, data: Any) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, p)


def seal(folder: Path, filenames: Iterable[str], manifest_name: str = "done.json") -> dict:
    root = Path(folder)
    entries = {}
    for name in sorted(set(filenames)):
        p = root / name
        if not p.is_file():
            raise FileNotFoundError(f"Cannot seal missing file: {p}")
        entries[name] = sha256_file(p)
    payload = {"complete": True, "files": entries}
    write_json(root / manifest_name, payload)
    return payload


def verify_seal(folder: Path, manifest_name: str = "done.json") -> dict:
    root = Path(folder)
    mf = root / manifest_name
    if not mf.is_file():
        raise FileNotFoundError(f"Missing seal manifest: {mf}")
    payload = read_json(mf)
    if not payload.get("complete"):
        raise ValueError(f"Incomplete seal manifest: {mf}")
    for name, expected_sha in payload.get("files", {}).items():
        p = root / name
        if not p.is_file():
            raise FileNotFoundError(f"Sealed file missing: {p}")
        if sha256_file(p) != expected_sha:
            raise ValueError(f"Sealed file checksum mismatch: {p}")
    return payload


def sigmoid_np(x: np.ndarray) -> np.ndarray:
    x = np.clip(np.asarray(x, dtype=np.float64), -35.0, 35.0)
    return 1.0 / (1.0 + np.exp(-x))


def logit_np(p: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    return np.log(p / (1.0 - p))
