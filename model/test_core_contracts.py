#!/usr/bin/env python3
"""Local contract, CohortProfile auto-adaptation, sparse drug_double, and LLM-gate tests for SynAdapt."""
import py_compile
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from gpu_selector import select_best_gpu
from synadapt.cohort_profile import compute_cohort_profile, standardize_continuous_target


def test_syntax() -> None:
    py_files = sorted(ROOT.rglob("*.py"))
    for f in py_files:
        py_compile.compile(str(f), doraise=True)
    print(f"[PASS] Syntax check passed for {len(py_files)} Python files.")


def test_gpu_selector_non_blocking() -> None:
    mock = [
        {"index": 0, "uuid": "GPU-0", "name": "A100-80GB", "memory_free_mib": 78000.0, "memory_total_mib": 81920.0, "memory_used_mib": 3920.0, "memory_free_ratio": 0.95, "utilization_gpu": 0.0, "active_processes": 0},
        {"index": 1, "uuid": "GPU-1", "name": "A100-80GB", "memory_free_mib": 55000.0, "memory_total_mib": 81920.0, "memory_used_mib": 26920.0, "memory_free_ratio": 0.67, "utilization_gpu": 85.0, "active_processes": 1},
    ]
    assert select_best_gpu(mock)["index"] == 0
    print("[PASS] Non-blocking GPU selector verified.")


def test_cohort_profile_auto_adaptation() -> None:
    rng = np.random.default_rng(42)

    def make_df(n_drugs: int, r_unlabeled: float, scale: float) -> pd.DataFrame:
        n = 600
        d1 = [f"D{i % n_drugs}" for i in range(n)]
        d2 = [f"D{(i + 1) % n_drugs}" for i in range(n)]
        cells = [f"C{i % 20}" for i in range(n)]
        mask = (np.arange(n) >= int(n * r_unlabeled)).astype(float)
        return pd.DataFrame({
            "drug1_key": d1,
            "drug2_key": d2,
            "cell_line": cells,
            "label": (np.arange(n) % 2),
            "loewe": rng.normal(0.0, scale, size=n),
            "class_mask": mask,
        })

    p_almanac = compute_cohort_profile(make_df(n_drugs=65, r_unlabeled=0.0, scale=58.0))
    p_oneil = compute_cohort_profile(make_df(n_drugs=24, r_unlabeled=0.0, scale=21.0))
    p_drugcomb = compute_cohort_profile(make_df(n_drugs=65, r_unlabeled=0.67, scale=15.0))

    assert p_almanac["auto_beta_0"] > p_oneil["auto_beta_0"]
    assert p_almanac["auto_beta_0"] > p_drugcomb["auto_beta_0"]
    assert p_drugcomb["auto_aux_weight"] > p_almanac["auto_aux_weight"]
    assert p_oneil["auto_aux_weight"] > p_almanac["auto_aux_weight"]

    z_std = standardize_continuous_target(np.array([-500.0, 0.0, 500.0]), p_almanac)
    assert np.all(np.abs(z_std) <= 6.0)
    print(
        f"[PASS] CohortProfile auto-adaptation verified: "
        f"ALMANAC(aux={p_almanac['auto_aux_weight']}, b0={p_almanac['auto_beta_0']}), "
        f"ONEIL(aux={p_oneil['auto_aux_weight']}, b0={p_oneil['auto_beta_0']}), "
        f"DrugComb(aux={p_drugcomb['auto_aux_weight']}, b0={p_drugcomb['auto_beta_0']})."
    )


def test_sparse_double_damped_inheritance() -> None:
    try:
        from synadapt.selection import select_candidate
    except ImportError:
        print("[SKIP] scikit-learn not installed in local sandbox; sparse drug_double test will run on GPU-server.")
        return

    rng = np.random.default_rng(7)
    n_s, n_d = 300, 40
    total = n_s + n_d
    y_s = np.zeros(n_s, dtype=int)
    y_s[:60] = 1
    y_d = np.zeros(n_d, dtype=int)
    y_d[:5] = 1  # < min_subgroup_count (20) positives -> triggers release damped inheritance
    df = pd.DataFrame({
        "label": np.concatenate([y_s, y_d]),
        "class_mask": np.ones(total, dtype=float),
        "cell_line": [f"C{i % 10}" for i in range(total)],
        "drug1_key": [f"D{i % 12}" for i in range(total)],
        "drug2_key": [f"D{(i + 3) % 12}" for i in range(total)],
        "drug_ood_mode": ["drug_single"] * n_s + ["drug_double"] * n_d,
    })
    p_base = np.clip(0.2 + 0.15 * df["label"].to_numpy() + rng.normal(0, 0.15, total), 0.01, 0.99)
    p_cand = np.clip(0.15 + 0.55 * df["label"].to_numpy() + rng.normal(0, 0.12, total), 0.01, 0.99)
    sel_cfg = {
        "alpha_grid": [0.05, 0.25, 0.5, 0.75, 1.0],
        "min_ap_gain": 0.0005,
        "max_auroc_drop": 0.001,
        "min_subgroup_count": 20,
        "sparse_double_damp": 0.5,
    }
    res = select_candidate([df], [p_base], {"synadapt_full": [p_cand]}, "drug", sel_cfg)
    ga = res["selected"]["group_alpha"]
    assert ga["drug_single"] > 0.0, f"Expected positive alpha_single, got {ga}"
    expected_d = round(0.5 * ga["drug_single"], 4)
    assert abs(ga["drug_double"] - expected_d) < 1e-6, f"Expected damped alpha_double={expected_d}, got {ga['drug_double']}"
    print(f"[PASS] Sparse drug_double damped inheritance verified: alpha_single={ga['drug_single']} -> alpha_double={ga['drug_double']}.")


def test_torch_release_if_available() -> None:
    try:
        import torch
        from synadapt.model import SynAdaptModel, synadapt_objective
    except ImportError:
        print("[SKIP] PyTorch not installed in local sandbox; SynAdaptModel test will run on GPU-server.")
        return

    dims = {"D": 64, "M": 768, "G": 32, "L": 48}
    B = 8
    z1 = {
        "Da": torch.randn(B, 64),
        "Db": torch.randn(B, 64),
        "Ma": torch.randn(B, 768),
        "Mb": torch.randn(B, 768),
        "G": torch.randn(B, 32),
        "La": torch.randn(B, 48),
        "Lb": torch.randn(B, 48),
        "_base_logit": torch.randn(B),
        "ctx": torch.rand(B, 8),
    }
    z2 = dict(z1, Da=z1["Db"], Db=z1["Da"], Ma=z1["Mb"], Mb=z1["Ma"], La=z1["Lb"], Lb=z1["La"])

    for arm in ("synadapt_full", "synadapt_no_llm", "synadapt_direct"):
        m = SynAdaptModel(dims=dims, arm=arm, hidden=32, n_members=3, ctx_dim=8, regime_init_bias=-0.3)
        m.eval()
        with torch.inference_mode():
            out1, w1, b1 = m(z1)
            out2, w2, b2 = m(z2)
        assert torch.allclose(out1, out2, atol=1e-5), f"{arm}: Drug A/B symmetry failed"
        assert torch.allclose(w1[:, :2].sum(dim=-1), torch.ones(B), atol=1e-5), f"{arm}: Chem weights (w_D+w_M) must sum to 1"
        if arm == "synadapt_no_llm":
            assert torch.allclose(w1[:, 2], torch.zeros(B), atol=1e-6), "no_llm must yield exact 0.0 w_L"
        else:
            assert float(w1[:, 2].mean()) > 0.02, f"{arm}: Dead-ReLU regression! w_L={float(w1[:, 2].mean())}"
            assert float(w1[:, 2].max()) <= 0.25 + 1e-6, f"{arm}: w_L exceeded 0.25 cap"

    # Verify non-zero step-1 gradient flow into LLM gate and proj_l (Dead-ReLU regression guard)
    m_grad = SynAdaptModel(dims=dims, arm="synadapt_full", hidden=32, n_members=2, ctx_dim=8, regime_init_bias=-0.3)
    m_grad.train()
    _, mod_w, _ = m_grad(z1)
    y_t = torch.tensor([0, 1, 0, 1, 0, 1, 0, 1], dtype=torch.float32)
    mask_t = torch.ones(B, dtype=torch.bool)
    aux_t = torch.randn(B)
    cell_t = torch.arange(B) % 2
    loss = synadapt_objective(
        m_grad.member_logits,
        m_grad.member_aux_regs,
        mod_w,
        y_t,
        mask_t,
        aux_t,
        cell_t,
        aux_weight=0.20,
        cell_rank_w=0.10,
        global_rank_w=0.05,
        llm_l2_w=0.005,
    )
    loss.backward()
    gate_grad = sum(p.grad.abs().sum().item() for n, p in m_grad.named_parameters() if "llm_gate" in n and p.grad is not None)
    proj_grad = sum(p.grad.abs().sum().item() for n, p in m_grad.named_parameters() if "proj_l" in n and p.grad is not None)
    assert gate_grad > 0.0, "llm_gate received zero gradient on step 1!"
    assert proj_grad > 0.0, "proj_l received zero gradient on step 1!"
    print(f"[PASS] PyTorch SynAdapt symmetry, live w_L gate & step-1 gradient flow verified (gate_grad={gate_grad:.4e}, proj_grad={proj_grad:.4e}).")



def test_release_config_clean_features() -> None:
    import json
    cfg = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))
    assert cfg["version"] == "release", f"Unexpected version: {cfg['version']}"
    assert float(cfg["training"]["cold_start_drug_prob"]) == 0.0, "cold_start_drug_prob must be 0.0 in release"
    assert float(cfg["selection"]["sparse_double_damp"]) == 0.5, "sparse_double_damp must be 0.5"
    assert float(cfg["training"]["llm_l2_weight"]) == 0.005, "llm_l2_weight must be 0.005"
    print("[PASS] release config verified: cold_start_drug_prob=0.0, sparse_double_damp=0.5, llm_l2_weight=0.005.")


if __name__ == "__main__":
    test_release_config_clean_features()
    test_syntax()
    test_gpu_selector_non_blocking()
    test_cohort_profile_auto_adaptation()
    test_sparse_double_damped_inheritance()
    test_torch_release_if_available()
    print("ALL_SYNADAPT_CORE_CONTRACT_TESTS_PASSED")
