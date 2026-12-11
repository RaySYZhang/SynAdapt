"""MatchMaker-compatible frozen base Tower, monotone Platt calibration, and multi-root base reuse.

Supports reusing sealed `base.pt` + `normalization.npz` from:
1. Prior SynAdapt-v1 runs (`<root>/runs/*/<dataset>/units/<split>/<seed>`)
2. MOSAIC v22_refit / benchmark_seeds_1202 runs (`shared/<dataset>/<split>/<seed>/outer`)
"""
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
from scipy.optimize import minimize
import torch
from torch import nn


def _linear(in_dim: int, out_dim: int, he: bool = False) -> nn.Linear:
    layer = nn.Linear(in_dim, out_dim)
    if he:
        nn.init.kaiming_normal_(layer.weight, nonlinearity="relu")
    else:
        nn.init.xavier_uniform_(layer.weight)
    nn.init.zeros_(layer.bias)
    return layer


class DSN(nn.Sequential):
    def __init__(self, in_dim: int, hidden: list):
        super().__init__(
            _linear(in_dim, hidden[0], he=True),
            nn.ReLU(),
            nn.Dropout(0.2),
            _linear(hidden[0], hidden[1]),
            nn.ReLU(),
            nn.Dropout(0.5),
            _linear(hidden[1], hidden[2]),
        )


class BaseTower(nn.Module):
    """Exact MatchMaker-style geometry compatible with v22_refit & SynAdapt-v1 `base.pt` weights."""

    def __init__(self, dims: Dict[str, int], width: int = 2048):
        super().__init__()
        h = [2048, 4096, 2048] if width == 2048 else [width, 2 * width, width]
        self.dsn1 = DSN(dims["D"] + dims["G"], h)
        self.dsn2 = DSN(dims["D"] + dims["G"], h)
        self.spn = nn.Sequential(
            _linear(2 * h[2], h[2]),
            nn.ReLU(),
            nn.Dropout(0.5),
            _linear(h[2], h[2] // 2),
            nn.ReLU(),
            _linear(h[2] // 2, 1),
        )

    def ordered(self, z: Dict[str, torch.Tensor], swap: bool = False) -> torch.Tensor:
        a, b = ("b", "a") if swap else ("a", "b")
        g = z["G"]
        ha = self.dsn1(torch.cat([z["D" + a], g], dim=-1))
        hb = self.dsn2(torch.cat([z["D" + b], g], dim=-1))
        return self.spn(torch.cat([ha, hb], dim=-1)).squeeze(-1)

    def forward(self, z: Dict[str, torch.Tensor]) -> torch.Tensor:
        return 0.5 * (self.ordered(z, swap=False) + self.ordered(z, swap=True))


def fit_monotone_platt(raw_scores: np.ndarray, labels: np.ndarray, mask: np.ndarray) -> Tuple[float, float]:
    """Fit monotone Platt scaling `z_cal = a * raw_z + c` (a > 0) via L-BFGS-B."""
    valid = np.asarray(mask, dtype=bool)
    y = np.asarray(labels, dtype=np.float64)[valid]
    r = np.asarray(raw_scores, dtype=np.float64)[valid]
    if len(np.unique(y)) != 2:
        raise ValueError("Platt calibration requires both positive and negative labels.")

    mu = float(np.mean(r))
    sd = float(np.std(r))
    if sd < 1e-8:
        sd = 1.0
    r_std = (r - mu) / sd

    def nll(params: np.ndarray) -> float:
        a, b = params[0], params[1]
        v = a * r_std + b
        return float(np.mean(np.logaddexp(0.0, v) - y * v) + 1e-4 * (a - 1.0) ** 2 + 1e-4 * b ** 2)

    res = minimize(nll, x0=np.array([1.0, 0.0]), bounds=[(1e-4, 25.0), (-20.0, 20.0)], method="L-BFGS-B")
    if not res.success or not np.isfinite(res.x).all():
        raise ValueError(f"Monotone Platt calibration failed: {res.message}")

    a_std, b_std = float(res.x[0]), float(res.x[1])
    a_orig = a_std / sd
    c_orig = b_std - a_std * mu / sd
    return float(a_orig), float(c_orig)


def _is_valid_base_dir(cand: Path) -> bool:
    return (cand / "base.pt").is_file() and (cand / "normalization.npz").is_file() and (cand / "done.json").is_file()


def try_find_reusable_base(
    search_roots: list, dataset_name: str, split: str, seed: int
) -> Optional[Path]:
    """Locate a sealed `base.pt` + `normalization.npz` from SynAdapt-v1 or MOSAIC v22_refit runs."""
    for root_str in search_roots or []:
        root = Path(root_str)
        if not root.exists():
            continue
        candidates = [
            # Direct SynAdapt-v1 unit layout
            root / dataset_name / "units" / split / str(seed),
            # Direct MOSAIC routing / v22_refit layout
            root / "shared" / dataset_name / split / str(seed) / "outer",
            root / dataset_name / "mosaic_anchor" / "shared" / dataset_name / split / str(seed) / "outer",
            root / dataset_name / "routing" / "formal" / "shared" / dataset_name / split / str(seed) / "outer",
        ]
        # Latest timestamped runs under SynAdapt/v1/runs/* or MOSAIC/v31_34/runs/*
        runs_dir = root / "runs"
        if runs_dir.is_dir():
            for run_dir in sorted(runs_dir.iterdir(), reverse=True):
                if not run_dir.is_dir():
                    continue
                # Skip tiny smoke runs when searching for formal/fast_probe bases
                if "smoke" in run_dir.name.lower():
                    continue
                candidates.append(run_dir / dataset_name / "units" / split / str(seed))
                candidates.append(
                    run_dir / dataset_name / "routing" / "formal" / "shared" / dataset_name / split / str(seed) / "outer"
                )
        for cand in candidates:
            if _is_valid_base_dir(cand):
                return cand
    return None
