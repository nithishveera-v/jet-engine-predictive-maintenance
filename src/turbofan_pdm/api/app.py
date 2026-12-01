"""FastAPI app: /health and /predict for turbofan RUL."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from fastapi import FastAPI, HTTPException, Request

from turbofan_pdm.api.schemas import (
    HealthResponse,
    PredictRequest,
    PredictResponse,
    RiskFlag,
)
from turbofan_pdm.api.service import (
    RISK_HORIZON_CYCLES,
    SEQUENCE_LENGTH,
    ModelNotAvailableError,
    ModelRegistry,
    assess_risk,
    predict_last_cycle,
)

SHORT_HISTORY_WARNING = (
    f"Fewer than {SEQUENCE_LENGTH} cycles supplied; the sequence model pads the front "
    "with the first cycle, so the estimate is less reliable."
)


def create_app(models_dir: str | Path | None = None) -> FastAPI:
    app = FastAPI(title="Turbofan PdM RUL API", version="0.1.0")
    app.state.registry = ModelRegistry(models_dir)

    @app.get("/health", response_model=HealthResponse)
    def health(request: Request) -> HealthResponse:
        reg: ModelRegistry = request.app.state.registry
        available = reg.available_subsets()
        return HealthResponse(
            status="ok" if available else "degraded",
            models_dir=str(reg.models_dir),
            available_subsets=available,
            best_models=reg.describe(),
        )

    @app.post("/predict", response_model=PredictResponse)
    def predict(req: PredictRequest, request: Request) -> PredictResponse:
        reg: ModelRegistry = request.app.state.registry
        try:
            loaded = reg.get(req.subset)
        except ModelNotAvailableError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

        rows = [c.model_dump() for c in req.cycles]
        df = pd.DataFrame(rows)
        df.insert(0, "unit_id", req.unit_id or 1)
        df = df.sort_values("cycle").reset_index(drop=True)
        last = predict_last_cycle(loaded, df).iloc[0]
        rul = float(last["predicted_rul"])
        risk = assess_risk(loaded, df, rul)
        return PredictResponse(
            subset=req.subset,
            unit_id=req.unit_id,
            model=loaded.model_name,
            n_cycles=len(df),
            last_cycle=int(last["cycle"]),
            rul_cycles=round(rul, 2),
            risk_30_cycles=RiskFlag(
                horizon_cycles=RISK_HORIZON_CYCLES,
                at_risk=risk.at_risk,
                source=risk.source,  # type: ignore[arg-type]
                model=risk.model,
                score=risk.score,
            ),
            warning=SHORT_HISTORY_WARNING if len(df) < SEQUENCE_LENGTH else None,
        )

    return app


app = create_app()
