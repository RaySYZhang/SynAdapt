"""Local unit tests for SynAdapt_VisExt_GPU-server_Patch (pure NumPy/Pandas/Matplotlib, no torch/umap required)."""
import tempfile
from pathlib import Path
import numpy as np
import pandas as pd

from run_extended_metrics import compute_ap, compute_auroc, compute_thresholded_metrics, evaluate_prediction_frame, df_to_md
import json
from run_embedding_and_symmetry_vis import (
    plot_four_stage_embeddings,
    plot_symmetry_and_synergy_scatter,
    resolve_dataset_path,
    resolve_synadapt_code_root,
)


def test_metrics_contracts():
    rng = np.random.default_rng(42)
    y = np.array([1] * 40 + [0] * 360, dtype=np.float64)
    score = np.concatenate([rng.normal(0.75, 0.15, 40), rng.normal(0.25, 0.15, 360)]).clip(0.0, 1.0)
    auroc = compute_auroc(y, score)
    ap = compute_ap(y, score)
    assert 0.90 < auroc <= 1.0, f"Unexpected AUROC: {auroc}"
    assert 0.65 < ap <= 1.0, f"Unexpected AP: {ap}"

    df = pd.DataFrame({"y": y, "score": score, "mask": np.ones_like(y)})
    res = evaluate_prediction_frame(df, "score", thr_mode="prevalence_quantile")
    for k in ["AUROC", "AP", "ACC", "BACC", "F1", "Precision", "Recall", "Kappa", "MCC"]:
        assert k in res and np.isfinite(res[k]), f"Missing/NaN metric: {k}"
    md = df_to_md(pd.DataFrame([res]))
    assert "| AUROC |" in md
    print("[PASS] test_metrics_contracts:", {k: round(res[k], 4) for k in ["AUROC", "AP", "ACC", "BACC", "F1", "Kappa"]})


def test_plotting_contracts():
    rng = np.random.default_rng(123)
    n = 300
    y = np.array([1] * 60 + [0] * 240, dtype=np.float64)
    # Synthetic 4 stages with progressively increasing class separation
    stages = []
    for idx, shift in enumerate([0.1, 0.6, 1.3, 2.2], 1):
        X = rng.normal(0.0, 1.0, size=(n, 32))
        X[y > 0.5, :4] += shift
        stages.append((f"Stage {idx}", X))

    p_ab = np.clip(0.15 + 0.65 * y + rng.normal(0, 0.08, n), 0.01, 0.99)
    p_ba = p_ab + rng.normal(0, 1e-7, n)  # exact symmetry up to float32 rounding
    obs_syn = -10.0 + 55.0 * y + rng.normal(0, 12.0, n)

    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        sep_df = plot_four_stage_embeddings(stages, y, "Synthetic", td_p / "emb.png", proj_method="pca", seed=42)
        assert (td_p / "emb.png").is_file() and (td_p / "emb.png").stat().st_size > 10000
        assert sep_df.iloc[-1]["fisher_ratio"] > sep_df.iloc[0]["fisher_ratio"]

        sym = plot_symmetry_and_synergy_scatter(p_ab, p_ba, obs_syn, p_ab, "Synthetic", td_p / "sym.png")
        assert (td_p / "sym.png").is_file() and (td_p / "sym.png").stat().st_size > 10000
        assert sym["pcc_symmetry"] > 0.999999 and sym["max_abs_diff"] < 1e-5
    print("[PASS] test_plotting_contracts: Fisher progression =", sep_df["fisher_ratio"].tolist(), "PCC_sym =", round(sym["pcc_symmetry"], 6))



def test_path_resolution_contracts():
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        code_dir = root / "SynAdapt"
        (code_dir / "synadapt").mkdir(parents=True)
        (code_dir / "synadapt" / "__init__.py").write_text("", encoding="utf-8")
        assert resolve_synadapt_code_root(code_dir) == code_dir

        ds_dir = root / "data" / "almanac_cosmic"
        ds_dir.mkdir(parents=True)
        run_dir = root / "runs" / "formal"
        (run_dir / "almanac_cosmic").mkdir(parents=True)
        (run_dir / "almanac_cosmic" / "plan.json").write_text(
            json.dumps({"data_path": str(ds_dir)}), encoding="utf-8"
        )
        assert resolve_dataset_path(code_dir, run_dir, "almanac_cosmic") == ds_dir
    print("[PASS] test_path_resolution_contracts")


if __name__ == "__main__":
    test_metrics_contracts()
    test_plotting_contracts()
    test_path_resolution_contracts()
    print("[ALL LOCAL UNIT TESTS PASSED]")
