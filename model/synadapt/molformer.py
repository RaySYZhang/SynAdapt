"""Offline MoLFormer-XL (768-dim) molecular feature extractor & deterministic NAS cache.

Follows the exact offline extraction contract verified on the GPU-server server:
- Local snapshot: `./models/MoLFormer-XL-both-10pct`
- Canonicalizes SMILES with RDKit (or falls back gracefully if RDKit is absent).
- Extracts 768-dim attention-masked mean-pooled last hidden states in eval mode (zero fine-tuning).
- Caches once per dataset to `<cache_dir>/<dataset_name>/molformer.npz` without touching raw dataset dirs.
"""
import json
from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd


def _collect_drug_smiles(dataset_root: Path, expected_ids: np.ndarray) -> Dict[str, str]:
    """Resolve drug_key -> SMILES from drug_mapping.csv or split CSVs."""
    root = Path(dataset_root)
    drugs: Dict[str, str] = {}

    mapping_csv = root / "drug_mapping.csv"
    if mapping_csv.is_file():
        df = pd.read_csv(mapping_csv, dtype=str, keep_default_na=False)
        if {"drug_key", "smiles"} <= set(df.columns):
            for k, s in zip(df["drug_key"], df["smiles"]):
                if k.strip() and s.strip():
                    drugs[k.strip()] = s.strip()

    # Fallback: scan split CSVs for smiles1 / smiles2 columns if any IDs remain missing
    missing = [str(k) for k in expected_ids if str(k) not in drugs]
    if missing:
        splits_dir = root / "splits"
        if splits_dir.is_dir():
            for csv_path in sorted(splits_dir.rglob("*.csv")):
                head = pd.read_csv(csv_path, nrows=1)
                if {"drug1_key", "drug2_key", "smiles1", "smiles2"} <= set(head.columns):
                    df = pd.read_csv(
                        csv_path,
                        usecols=["drug1_key", "drug2_key", "smiles1", "smiles2"],
                        dtype=str,
                        keep_default_na=False,
                    )
                    for i in (1, 2):
                        for k, s in zip(df[f"drug{i}_key"], df[f"smiles{i}"]):
                            if k.strip() and s.strip() and k.strip() not in drugs:
                                drugs[k.strip()] = s.strip()
                    if all(str(k) in drugs for k in expected_ids):
                        break

    still_missing = [str(k) for k in expected_ids if str(k) not in drugs]
    if still_missing:
        raise ValueError(
            f"Missing SMILES for {len(still_missing)} drugs in {root} (e.g. {still_missing[:5]}). "
            "Ensure drug_mapping.csv or split smiles1/smiles2 exists."
        )
    return drugs


def ensure_molformer_features(
    dataset_name: str,
    dataset_root: Path,
    drug_ids: np.ndarray,
    model_path: str,
    cache_root: Path,
    device: str = "cuda",
) -> dict:
    """Load cached 768-dim MoLFormer-XL embeddings or extract offline once and cache to NAS."""
    expected_ids = np.asarray([str(x) for x in drug_ids], dtype=str)
    cache_dir = Path(cache_root) / dataset_name
    cache_file = cache_dir / "molformer.npz"

    # 1. Check existing cache and verify exact drug ID coverage
    if cache_file.is_file():
        with np.load(cache_file, allow_pickle=False) as z:
            c_ids = z["ids"].astype(str)
            c_x = z["x"].astype(np.float32)
        if set(expected_ids) <= set(c_ids) and c_x.shape[1] == 768 and np.isfinite(c_x).all():
            lookup = {k: i for i, k in enumerate(c_ids)}
            aligned_x = c_x[[lookup[k] for k in expected_ids]].astype(np.float32)
            print(f"[MOLFORMER_CACHE] Loaded cached 768d embeddings for {dataset_name} ({len(expected_ids)} drugs)", flush=True)
            return {
                "ids": expected_ids,
                "x": aligned_x,
                "lookup": {k: i for i, k in enumerate(expected_ids)},
            }

    # 2. Extract offline using local MoLFormer-XL snapshot
    base = Path(model_path)
    if not base.is_dir():
        raise FileNotFoundError(f"Local MoLFormer-XL snapshot not found: {base}")

    import torch
    from transformers import AutoModel, AutoTokenizer

    try:
        from rdkit import Chem
    except ImportError:
        Chem = None

    drugs = _collect_drug_smiles(Path(dataset_root), expected_ids)
    print(f"[MOLFORMER_EXTRACT] Extracting 768d embeddings for {len(expected_ids)} drugs from {base}...", flush=True)

    tok = AutoTokenizer.from_pretrained(str(base), trust_remote_code=True, local_files_only=True)
    model = (
        AutoModel.from_pretrained(str(base), trust_remote_code=True, local_files_only=True, deterministic_eval=True)
        .to(device)
        .eval()
    )
    torch.manual_seed(20260929)

    rows = []
    for k in expected_ids:
        smi = drugs[str(k)]
        if Chem is not None:
            mol = Chem.MolFromSmiles(smi)
            if mol is None:
                raise ValueError(f"Invalid SMILES for drug {k}: {smi}")
            smi = Chem.MolToSmiles(mol, canonical=True)
        inputs = tok(smi, return_tensors="pt", padding=True, truncation=True, max_length=202).to(device)
        with torch.inference_mode():
            h = model(**inputs).last_hidden_state
            mask = inputs["attention_mask"][..., None]
            vec = (h * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)
        rows.append(vec[0].detach().cpu().numpy().astype(np.float32))

    del model, tok
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    x = np.asarray(rows, dtype=np.float32)
    if x.shape != (len(expected_ids), 768) or not np.isfinite(x).all() or (np.linalg.norm(x, axis=1) == 0).any():
        raise ValueError(f"Invalid extracted MoLFormer matrix shape={x.shape}")

    cache_dir.mkdir(parents=True, exist_ok=True)
    tmp_npz = cache_dir / "molformer.tmp.npz"
    np.savez_compressed(tmp_npz, ids=expected_ids, x=x)
    tmp_npz.replace(cache_file)
    (cache_dir / "molformer_meta.json").write_text(
        json.dumps({"dataset": dataset_name, "model_path": str(base), "shape": list(x.shape)}, indent=2),
        encoding="utf-8",
    )
    print(f"[MOLFORMER_SAVED] Cached {x.shape} embeddings to {cache_file}", flush=True)
    return {
        "ids": expected_ids,
        "x": x,
        "lookup": {k: i for i, k in enumerate(expected_ids)},
    }
