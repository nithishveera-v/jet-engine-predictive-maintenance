"""NASA C-MAPSS data loaders and piecewise-linear RUL labeling."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

INDEX_COLS: list[str] = ["unit_id", "cycle"]
OP_SETTING_COLS: list[str] = ["op_setting_1", "op_setting_2", "op_setting_3"]
SENSOR_COLS: list[str] = [f"sensor_{i}" for i in range(1, 22)]
ALL_COLS: list[str] = INDEX_COLS + OP_SETTING_COLS + SENSOR_COLS

SENSOR_DESCRIPTIONS: dict[str, str] = {
    "sensor_1": "T2 (Total temperature at fan inlet, °R)",
    "sensor_2": "T24 (Total temperature at LPC outlet, °R)",
    "sensor_3": "T30 (Total temperature at HPC outlet, °R)",
    "sensor_4": "T50 (Total temperature at LPT outlet, °R)",
    "sensor_5": "P2 (Pressure at fan inlet, psia)",
    "sensor_6": "P15 (Total pressure in bypass-duct, psia)",
    "sensor_7": "P30 (Total pressure at HPC outlet, psia)",
    "sensor_8": "Nf (Physical fan speed, rpm)",
    "sensor_9": "Nc (Physical core speed, rpm)",
    "sensor_10": "epr (Engine pressure ratio P50/P2, —)",
    "sensor_11": "Ps30 (Static pressure at HPC outlet, psia)",
    "sensor_12": "phi (Ratio of fuel flow to Ps30, pps/psi)",
    "sensor_13": "NRf (Corrected fan speed, rpm)",
    "sensor_14": "NRc (Corrected core speed, rpm)",
    "sensor_15": "BPR (Bypass ratio, —)",
    "sensor_16": "farB (Burner fuel-air ratio, —)",
    "sensor_17": "htBleed (Bleed enthalpy, —)",
    "sensor_18": "Nf_dmd (Demanded fan speed, rpm)",
    "sensor_19": "PCNfR_dmd (Demanded corrected fan speed, rpm)",
    "sensor_20": "W31 (HPT coolant bleed, lbm/s)",
    "sensor_21": "W32 (LPT coolant bleed, lbm/s)",
}


@dataclass(frozen=True)
class SubsetInfo:
    """Metadata describing each C-MAPSS sub-dataset."""

    name: str
    operating_conditions: int
    fault_modes: int
    description: str


SUBSET_METADATA: dict[str, SubsetInfo] = {
    "FD001": SubsetInfo("FD001", 1, 1, "Sea level; HPC degradation"),
    "FD002": SubsetInfo("FD002", 6, 1, "Six flight conditions; HPC degradation"),
    "FD003": SubsetInfo("FD003", 1, 2, "Sea level; HPC + Fan degradation"),
    "FD004": SubsetInfo("FD004", 6, 2, "Six flight conditions; HPC + Fan degradation"),
}


def _resolve_raw_file(file_path: Path) -> Path:
    """Return ``file_path`` or its gzip twin (``<name>.gz``, used by the bundled demo data)."""
    gz = file_path.with_name(file_path.name + ".gz")
    return gz if not file_path.exists() and gz.exists() else file_path


def _read_cmapss_table(file_path: Path) -> pd.DataFrame:
    """Read a whitespace-delimited C-MAPSS trajectory file (26 columns, optionally gzipped)."""
    file_path = _resolve_raw_file(file_path)
    if not file_path.exists():
        raise FileNotFoundError(f"C-MAPSS data file not found: {file_path}")

    df = pd.read_csv(file_path, sep=r"\s+", header=None)
    if df.shape[1] != len(ALL_COLS):
        raise ValueError(f"Expected {len(ALL_COLS)} columns in {file_path}, got {df.shape[1]}.")

    df.columns = ALL_COLS
    df["unit_id"] = df["unit_id"].astype("int64")
    df["cycle"] = df["cycle"].astype("int64")
    for col in OP_SETTING_COLS + SENSOR_COLS:
        df[col] = df[col].astype("float64")
    return df


def _read_rul_vector(file_path: Path) -> pd.Series:
    """Read ground-truth end-of-trajectory RUL values for test units."""
    file_path = _resolve_raw_file(file_path)
    if not file_path.exists():
        raise FileNotFoundError(f"C-MAPSS RUL file not found: {file_path}")

    rul = pd.read_csv(file_path, sep=r"\s+", header=None).iloc[:, 0]
    rul.name = "rul"
    return rul.astype("int64")


def add_piecewise_rul(df: pd.DataFrame, rul_cap: int = 125) -> pd.DataFrame:
    """Attach raw and piecewise-capped RUL labels to a run-to-failure training dataframe."""
    if rul_cap <= 0:
        raise ValueError(f"rul_cap must be positive, got {rul_cap}.")

    out = df.copy()
    max_cycles = out.groupby("unit_id")["cycle"].transform("max")
    out["rul_raw"] = (max_cycles - out["cycle"]).astype("int64")
    out["rul"] = np.minimum(out["rul_raw"], rul_cap).astype("int64")
    return out


def attach_test_rul(
    test_df: pd.DataFrame,
    rul_series: pd.Series,
    rul_cap: int = 125,
) -> pd.DataFrame:
    """Attach piecewise-capped RUL labels across all cycles of a test dataframe."""
    if rul_cap <= 0:
        raise ValueError(f"rul_cap must be positive, got {rul_cap}.")

    unit_ids = sorted(test_df["unit_id"].unique().tolist())
    if len(unit_ids) != len(rul_series):
        raise ValueError(
            f"Mismatch between test units ({len(unit_ids)}) and RUL entries ({len(rul_series)})."
        )

    end_rul_map = dict(zip(unit_ids, rul_series.to_numpy(dtype="int64"), strict=True))
    out = test_df.copy()
    max_observed = out.groupby("unit_id")["cycle"].transform("max")
    end_rul = out["unit_id"].map(end_rul_map).astype("int64")
    total_life = max_observed + end_rul
    out["rul_raw"] = (total_life - out["cycle"]).astype("int64")
    out["rul"] = np.minimum(out["rul_raw"], rul_cap).astype("int64")
    return out


def get_test_last_cycles(
    test_df: pd.DataFrame,
    rul_series: pd.Series,
    rul_cap: int = 125,
) -> pd.DataFrame:
    """Return the final observed cycle per test unit with ground-truth capped RUL."""
    labeled = attach_test_rul(test_df, rul_series=rul_series, rul_cap=rul_cap)
    idx = labeled.groupby("unit_id")["cycle"].idxmax()
    return labeled.loc[idx].sort_values("unit_id").reset_index(drop=True)


def load_subset(
    raw_dir: str | Path,
    subset: str,
    rul_cap: int = 125,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
    """Load train (with piecewise RUL), test, and test end-of-sequence RUL for one subset."""
    if subset not in SUBSET_METADATA:
        raise ValueError(
            f"Unknown C-MAPSS subset '{subset}'. Expected one of {list(SUBSET_METADATA)}."
        )

    base = Path(raw_dir)
    train_raw = _read_cmapss_table(base / f"train_{subset}.txt")
    test_raw = _read_cmapss_table(base / f"test_{subset}.txt")
    rul_series = _read_rul_vector(base / f"RUL_{subset}.txt")

    train_df = add_piecewise_rul(train_raw, rul_cap=rul_cap)
    return train_df, test_raw, rul_series


def load_test_subset(raw_dir: str | Path, subset: str) -> tuple[pd.DataFrame, pd.Series]:
    """Load only the official test trajectories and their end-of-sequence RUL (no train file)."""
    if subset not in SUBSET_METADATA:
        raise ValueError(
            f"Unknown C-MAPSS subset '{subset}'. Expected one of {list(SUBSET_METADATA)}."
        )
    base = Path(raw_dir)
    return (
        _read_cmapss_table(base / f"test_{subset}.txt"),
        _read_rul_vector(base / f"RUL_{subset}.txt"),
    )


def load_all_subsets(
    raw_dir: str | Path,
    subsets: list[str] | None = None,
    rul_cap: int = 125,
) -> dict[str, tuple[pd.DataFrame, pd.DataFrame, pd.Series]]:
    """Load all requested C-MAPSS subsets."""
    target_subsets = subsets or list(SUBSET_METADATA.keys())
    return {subset: load_subset(raw_dir, subset, rul_cap=rul_cap) for subset in target_subsets}
