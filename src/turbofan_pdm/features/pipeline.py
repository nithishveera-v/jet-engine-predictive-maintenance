"""Shared leakage-free feature pipeline for tabular and sequence RUL models."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

from turbofan_pdm.data.loader import OP_SETTING_COLS, SENSOR_COLS
from turbofan_pdm.features.regimes import RegimeNormalizer
from turbofan_pdm.features.selection import detect_flat_sensors


class RULFeaturePipeline:
    """Fits flat-sensor removal and per-regime normalization strictly on training data,
    then builds causal rolling-window tabular features or sequence windows without leakage.
    """

    def __init__(
        self,
        op_cols: Sequence[str] | None = None,
        sensor_cols: Sequence[str] | None = None,
        n_regimes: int = 1,
        rolling_windows: Sequence[int] = (5, 15),
        flat_std_threshold: float = 1e-6,
        flat_unique_threshold: int = 1,
        random_state: int = 42,
    ) -> None:
        if n_regimes < 1:
            raise ValueError(f"n_regimes must be >= 1, got {n_regimes}.")
        self.op_cols = list(op_cols or OP_SETTING_COLS)
        self.sensor_cols = list(sensor_cols or SENSOR_COLS)
        self.n_regimes = n_regimes
        self.rolling_windows = [int(w) for w in rolling_windows]
        self.flat_std_threshold = flat_std_threshold
        self.flat_unique_threshold = flat_unique_threshold
        self.random_state = random_state

        self.flat_sensors_: list[str] = []
        self.informative_sensors_: list[str] = []
        self.normalizer_: RegimeNormalizer | None = None
        self.cycle_scale_: float = 1.0
        self.tabular_feature_cols_: list[str] = []
        self.sequence_feature_cols_: list[str] = []

    def _detect_flat_on_train(self, train_df: pd.DataFrame) -> tuple[list[str], list[str]]:
        if self.n_regimes == 1:
            rep = detect_flat_sensors(
                train_df,
                sensor_cols=self.sensor_cols,
                std_threshold=self.flat_std_threshold,
                unique_threshold=self.flat_unique_threshold,
            )
            return rep.flat_sensors, rep.informative_sensors

        # For multi-regime datasets, detect sensors that are flat within every operating regime.
        probe_norm = RegimeNormalizer(
            op_cols=self.op_cols,
            sensor_cols=self.sensor_cols,
            n_regimes=self.n_regimes,
            random_state=self.random_state,
        ).fit(train_df)
        regimes = probe_norm.predict_regimes(train_df)
        temp = train_df[self.sensor_cols].copy()
        temp["_regime"] = regimes
        max_within_std = temp.groupby("_regime")[self.sensor_cols].std(ddof=0).max(axis=0)
        flat = max_within_std[max_within_std <= self.flat_std_threshold].index.tolist()
        informative = [c for c in self.sensor_cols if c not in flat]
        return flat, informative

    def fit(self, train_df: pd.DataFrame) -> RULFeaturePipeline:
        """Fit flat-sensor mask, operating-regime scalers, and cycle scale on train_df only."""
        self.flat_sensors_, self.informative_sensors_ = self._detect_flat_on_train(train_df)
        if not self.informative_sensors_:
            raise ValueError("All sensors were classified as flat; cannot build features.")

        self.normalizer_ = RegimeNormalizer(
            op_cols=self.op_cols,
            sensor_cols=self.informative_sensors_,
            n_regimes=self.n_regimes,
            random_state=self.random_state,
        ).fit(train_df)

        self.cycle_scale_ = max(float(train_df["cycle"].max()), 1.0)

        tab_cols = ["cycle_scaled", *self.informative_sensors_]
        for sensor in self.informative_sensors_:
            for w in self.rolling_windows:
                tab_cols.append(f"{sensor}_rmean_{w}")
                tab_cols.append(f"{sensor}_rstd_{w}")
                tab_cols.append(f"{sensor}_delta_{w}")
        self.tabular_feature_cols_ = tab_cols
        self.sequence_feature_cols_ = ["cycle_scaled", *self.informative_sensors_]
        return self

    def transform_normalized(self, df: pd.DataFrame) -> pd.DataFrame:
        """Normalize informative sensors per regime using parameters fitted on train_df."""
        if self.normalizer_ is None:
            raise RuntimeError("RULFeaturePipeline must be fitted before transform.")

        out = self.normalizer_.transform(df)
        to_drop = [c for c in self.flat_sensors_ if c in out.columns]
        if to_drop:
            out = out.drop(columns=to_drop)
        out["cycle_scaled"] = out["cycle"].astype("float64") / self.cycle_scale_
        return out

    def transform_tabular(self, df: pd.DataFrame) -> tuple[np.ndarray, pd.DataFrame]:
        """Build causal per-engine rolling-window tabular features aligned to input df order."""
        norm_df = self.transform_normalized(df)
        orig_index = norm_df.index

        sorted_df = norm_df.sort_values(["unit_id", "cycle"]).copy()
        feature_frames: dict[str, pd.Series] = {
            "cycle_scaled": sorted_df["cycle_scaled"],
        }
        grouped = sorted_df.groupby("unit_id", sort=False)

        for sensor in self.informative_sensors_:
            feature_frames[sensor] = sorted_df[sensor]
            for w in self.rolling_windows:
                rmean = grouped[sensor].transform(
                    lambda s, win=w: s.rolling(win, min_periods=1).mean()
                )
                rstd = (
                    grouped[sensor]
                    .transform(lambda s, win=w: s.rolling(win, min_periods=1).std(ddof=0))
                    .fillna(0.0)
                )
                # Causal delta vs min(t, w) steps ago within the same engine
                delta = grouped[sensor].transform(
                    lambda s, win=w: s - s.shift(win).fillna(s.iloc[0])
                )
                feature_frames[f"{sensor}_rmean_{w}"] = rmean
                feature_frames[f"{sensor}_rstd_{w}"] = rstd
                feature_frames[f"{sensor}_delta_{w}"] = delta

        feat_df = pd.DataFrame(feature_frames, index=sorted_df.index).loc[orig_index]
        X = feat_df[self.tabular_feature_cols_].to_numpy(dtype="float32")
        return X, norm_df

    def build_sequences(
        self,
        df: pd.DataFrame,
        sequence_length: int = 30,
        last_cycle_only: bool = False,
    ) -> tuple[np.ndarray, np.ndarray | None, pd.DataFrame]:
        """Build causal fixed-length sequences (N, L, F) per engine with front edge-padding."""
        if sequence_length < 1:
            raise ValueError(f"sequence_length must be >= 1, got {sequence_length}.")

        norm_df = self.transform_normalized(df)
        sorted_df = norm_df.sort_values(["unit_id", "cycle"]).copy()

        seq_chunks: list[np.ndarray] = []
        meta_rows: list[pd.DataFrame] = []

        for _, group in sorted_df.groupby("unit_id", sort=True):
            mat = group[self.sequence_feature_cols_].to_numpy(dtype="float32")
            pad = np.repeat(mat[0:1], repeats=sequence_length - 1, axis=0)
            padded = np.vstack([pad, mat])
            windows = sliding_window_view(padded, window_shape=sequence_length, axis=0)
            # sliding_window_view places window axis last: (T, F, L) -> (T, L, F)
            windows = np.transpose(windows, (0, 2, 1))
            if last_cycle_only:
                seq_chunks.append(windows[-1:])
                meta_rows.append(group.iloc[-1:])
            else:
                seq_chunks.append(windows)
                meta_rows.append(group)

        X_seq = np.concatenate(seq_chunks, axis=0).astype("float32", copy=False)
        meta_df = pd.concat(meta_rows, axis=0).reset_index(drop=True)
        y = meta_df["rul"].to_numpy(dtype="float32") if "rul" in meta_df.columns else None
        return X_seq, y, meta_df
