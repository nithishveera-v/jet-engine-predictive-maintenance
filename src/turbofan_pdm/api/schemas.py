"""Pydantic request/response schemas for the RUL API."""

from __future__ import annotations

import math
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

Subset = Literal["FD001", "FD002", "FD003", "FD004"]
MAX_CYCLES = 1000


class CycleRecord(BaseModel):
    """One flight cycle: operating settings plus the 21 C-MAPSS sensors."""

    model_config = ConfigDict(extra="forbid")

    cycle: int = Field(ge=1, description="Cycle number of the engine (1-based).")
    op_setting_1: float
    op_setting_2: float
    op_setting_3: float
    sensor_1: float
    sensor_2: float
    sensor_3: float
    sensor_4: float
    sensor_5: float
    sensor_6: float
    sensor_7: float
    sensor_8: float
    sensor_9: float
    sensor_10: float
    sensor_11: float
    sensor_12: float
    sensor_13: float
    sensor_14: float
    sensor_15: float
    sensor_16: float
    sensor_17: float
    sensor_18: float
    sensor_19: float
    sensor_20: float
    sensor_21: float

    @model_validator(mode="after")
    def _finite(self) -> CycleRecord:
        for name, value in self.model_dump().items():
            if isinstance(value, float) and not math.isfinite(value):
                raise ValueError(f"{name} must be a finite number.")
        return self


class PredictRequest(BaseModel):
    """An engine's recent sensor history (oldest to newest, or any order; sorted by cycle)."""

    model_config = ConfigDict(extra="forbid")

    subset: Subset = Field(description="C-MAPSS subset the engine belongs to (picks the model).")
    unit_id: int | None = Field(default=None, ge=1, description="Optional engine id, echoed back.")
    cycles: list[CycleRecord] = Field(min_length=1, max_length=MAX_CYCLES)

    @field_validator("cycles")
    @classmethod
    def _unique_cycles(cls, v: list[CycleRecord]) -> list[CycleRecord]:
        nums = [c.cycle for c in v]
        if len(set(nums)) != len(nums):
            raise ValueError("cycle numbers must be unique.")
        return v


class RiskFlag(BaseModel):
    horizon_cycles: int
    at_risk: bool
    source: Literal["p3_classifier", "rul_threshold_fallback"] = Field(
        description=(
            "p3_classifier: flag from the P3 'fails within 30 cycles' classifier at its "
            "cost-optimal threshold. rul_threshold_fallback: no classifier bundle for this "
            "subset, flag is predicted RUL <= horizon."
        )
    )
    model: str = Field(description="Model that produced the flag (classifier name or fallback).")
    score: float | None = Field(
        default=None,
        description="Raw classifier score (probability for logistic regression / forest).",
    )


class PredictResponse(BaseModel):
    subset: Subset
    unit_id: int | None
    model: str
    n_cycles: int
    last_cycle: int
    rul_cycles: float = Field(description="Predicted remaining useful life (cycles, cap 125).")
    risk_30_cycles: RiskFlag
    warning: str | None = None


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    models_dir: str
    available_subsets: list[str]
    best_models: dict[str, dict]
