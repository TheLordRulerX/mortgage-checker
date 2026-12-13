"""HTTP API for the mortgage pre-application checker.

Run from the repository root:  python -m uvicorn api.main:app
"""

import json
import logging
import threading
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field

from src.features import DTI_BANDS
from src.predict import DEFAULT_MODEL_PATH, DenialPredictor


DEFAULT_METADATA_PATH = DEFAULT_MODEL_PATH.with_name("metadata.json")
DISCLAIMER = (
    "Educational estimate only, not a lending decision or advice. It is based on "
    "2022 New Jersey home purchase applications and does not include credit score "
    "or credit history. If the lender arrives at these figures, this is the estimate."
)
logger = logging.getLogger(__name__)


class PredictRequest(BaseModel):
    """One planned purchase. Money is in dollars; income is per year."""

    # strict: no "100000" or true in place of a number. forbid: catch misspelled fields.
    model_config = ConfigDict(strict=True, extra="forbid", allow_inf_nan=False)

    loan_amount: float = Field(gt=0)
    property_value: float = Field(gt=0)
    income: float = Field(gt=0)
    dti_band: Literal[DTI_BANDS]
    loan_term: int = Field(gt=0, le=600, description="Months")
    loan_type: Literal["Conventional", "FHA", "VA", "USDA"]
    lien_status: Literal["First", "Second"]
    construction_method: Literal["Site-built", "Manufactured"]
    total_units: int = Field(ge=1, le=4)


class Contribution(BaseModel):
    feature: str
    name: str
    value: str
    shap_value: float
    direction: str


class PredictResponse(BaseModel):
    probability: float
    above_threshold: bool
    threshold: float
    contributions: list[Contribution]
    disclaimer: str


def create_app(
    model_path: Path = DEFAULT_MODEL_PATH, metadata_path: Path = DEFAULT_METADATA_PATH
) -> FastAPI:
    """Build the app. Tests pass their own paths."""

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        # Load once at startup. On failure keep running and answer 503.
        app.state.predictor = None
        try:
            app.state.predictor = DenialPredictor(model_path)
        except Exception:
            logger.exception("Could not load the model from %s", model_path)
        yield

    app = FastAPI(title="Mortgage Pre-Application Checker", lifespan=lifespan)
    # Requests run in several threads; take turns using the shared model.
    lock = threading.Lock()

    def get_predictor(request: Request) -> DenialPredictor:
        predictor = request.app.state.predictor
        if predictor is None:
            raise HTTPException(503, "The model is not available.")
        return predictor

    @app.exception_handler(RequestValidationError)
    async def invalid_request(request: Request, error: RequestValidationError):
        # Do not echo the input back: it is personal, and NaN cannot be sent as JSON.
        details = [{"loc": e["loc"], "msg": e["msg"], "type": e["type"]} for e in error.errors()]
        return JSONResponse(status_code=422, content={"detail": details})

    @app.get("/health")
    def health(request: Request) -> dict[str, str]:
        get_predictor(request)
        return {"status": "ok"}

    @app.get("/metadata")
    def metadata(request: Request) -> dict[str, Any]:
        predictor = get_predictor(request)
        try:
            saved = json.loads(Path(metadata_path).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            logger.warning("Could not read %s", metadata_path)
            saved = {}
        keys = ("created_utc", "data", "rows", "denial_rate", "test_scores")
        return {
            **{key: saved.get(key) for key in keys},
            "threshold": predictor.threshold,
            "dti_bands": list(DTI_BANDS),
            "disclaimer": DISCLAIMER,
        }

    @app.post("/predict", response_model=PredictResponse)
    def predict(body: PredictRequest, request: Request):
        predictor = get_predictor(request)
        try:
            with lock:
                result = predictor.predict(body.model_dump())
        except ValueError as error:
            raise HTTPException(422, str(error)) from error
        return {**result, "disclaimer": DISCLAIMER}

    return app


app = create_app()
