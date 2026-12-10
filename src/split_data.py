"""Reproducible stratified dataset splitter for versioned synthetic datasets."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

try:
    from .data_validate import ID_COLUMN
    from .preprocessing import TARGET, validate_inputs
except (ImportError, ValueError):
    from src.data_validate import ID_COLUMN
    from src.preprocessing import TARGET, validate_inputs

SPLITTER_VERSION = "1.0.0"


def _sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _validate_source_frame(df):
    if df.empty:
        raise ValueError("Source dataset is empty.")
    if TARGET not in df.columns or df[TARGET].isna().any():
        raise ValueError(f"Source dataset must contain non-null '{TARGET}'.")
    if not df[TARGET].isin([0, 1]).all() or df[TARGET].nunique() != 2:
        raise ValueError(f"'{TARGET}' must contain both binary classes (0 and 1).")
    if ID_COLUMN not in df.columns or df[ID_COLUMN].isna().any() or not df[ID_COLUMN].is_unique:
        raise ValueError(f"Source dataset must contain unique, non-null '{ID_COLUMN}' values.")
    validate_inputs(df)


def split_dataset(
    input_csv,
    output_dir=None,
    seed=42,
    train_ratio=0.70,
    val_ratio=0.15,
    test_ratio=0.15,
    dataset_id=None,
    overwrite=False,
):
    """Perform a reproducible two-stage stratified 70/15/15 split and write split_manifest.json."""
    if min(train_ratio, val_ratio, test_ratio) <= 0:
        raise ValueError("Split proportions must all be positive.")
    if not np.isclose(train_ratio + val_ratio + test_ratio, 1.0, atol=1e-6):
        raise ValueError("Split proportions must sum to 1.0.")

    input_csv = Path(input_csv)
    if not input_csv.exists():
        raise FileNotFoundError(f"Source CSV not found: {input_csv}")

    out_dir = Path(output_dir) if output_dir is not None else input_csv.parent / "splits"
    if out_dir.exists() and any(out_dir.iterdir()) and not overwrite:
        raise FileExistsError(
            f"Split output directory '{out_dir}' already exists and is not empty. "
            "Choose a different --output-dir or pass --overwrite explicitly."
        )

    df = pd.read_csv(input_csv)
    _validate_source_frame(df)

    # Stage 1: train vs (validation + test)
    temp_ratio = val_ratio + test_ratio
    train_df, temp_df = train_test_split(
        df,
        test_size=temp_ratio,
        stratify=df[TARGET].astype(int),
        random_state=int(seed),
    )

    # Stage 2: validation vs test
    relative_test = test_ratio / temp_ratio
    val_df, test_df = train_test_split(
        temp_df,
        test_size=relative_test,
        stratify=temp_df[TARGET].astype(int),
        random_state=int(seed),
    )

    partitions_map = {"train": train_df, "validation": val_df, "test": test_df}
    id_sets = {}
    for name, part in partitions_map.items():
        if part[TARGET].nunique() != 2:
            raise ValueError(f"Partition '{name}' does not contain both target classes.")
        if not part[ID_COLUMN].is_unique:
            raise ValueError(f"Partition '{name}' has duplicate '{ID_COLUMN}' values.")
        id_sets[name] = set(part[ID_COLUMN])

    overlap_count = (
        len(id_sets["train"] & id_sets["validation"])
        + len(id_sets["train"] & id_sets["test"])
        + len(id_sets["validation"] & id_sets["test"])
    )
    if overlap_count > 0:
        raise ValueError("Customer ID overlap detected across split partitions.")

    out_dir.mkdir(parents=True, exist_ok=True)
    partition_meta = {}
    for name, part in partitions_map.items():
        out_path = out_dir / f"{name}_raw.csv"
        part.to_csv(out_path, index=False)
        counts = {str(int(k)): int(v) for k, v in part[TARGET].value_counts().to_dict().items()}
        partition_meta[name] = {
            "file": out_path.name,
            "rows": int(len(part)),
            "class_counts": counts,
            "default_prevalence": round(float(part[TARGET].mean()), 6),
            "sha256": _sha256_file(out_path),
        }

    resolved_id = dataset_id or input_csv.stem
    manifest = {
        "source_dataset_id": resolved_id,
        "source_csv": input_csv.name,
        "source_csv_sha256": _sha256_file(input_csv),
        "splitter_version": SPLITTER_VERSION,
        "random_seed": int(seed),
        "proportions": {
            "train": float(train_ratio),
            "validation": float(val_ratio),
            "test": float(test_ratio),
        },
        "partitions": partition_meta,
        "customer_id_overlap_verified": True,
        "customer_id_overlap_count": int(overlap_count),
        "generated_at": datetime.now(timezone.utc).isoformat(),
    }
    manifest_path = out_dir / "split_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return out_dir, manifest_path, manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        default=ROOT / "data" / "generated" / "creditguard_v2" / "creditguard_v2.csv",
    )
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-ratio", type=float, default=0.70)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--test-ratio", type=float, default=0.15)
    parser.add_argument("--dataset-id", type=str, default=None)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    try:
        splits_dir, manifest_file, info = split_dataset(
            input_csv=args.input,
            output_dir=args.output_dir,
            seed=args.seed,
            train_ratio=args.train_ratio,
            val_ratio=args.val_ratio,
            test_ratio=args.test_ratio,
            dataset_id=args.dataset_id,
            overwrite=args.overwrite,
        )
        print(json.dumps({"splits_dir": str(splits_dir), "manifest": str(manifest_file), **info}, indent=2))
    except (FileExistsError, FileNotFoundError, ValueError) as err:
        parser.exit(2, f"Error: {err}\n")
