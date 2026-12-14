"""LAB7 joblib-backed parallel batch endpoint, keeping one immutable model snapshot."""
import os
from typing import Literal

from fastapi import HTTPException
from pydantic import BaseModel, ConfigDict, Field

from lab6.service import PredictRequest, PredictResponse


class BatchRequest(BaseModel):
    model_config = ConfigDict(extra='forbid')
    items: list[PredictRequest] = Field(min_length=1, max_length=256)
    workers: int = Field(1, ge=1, le=256)
    backend: Literal['threading', 'loky'] = 'threading'


def add_batch(app, cfg):
    @app.post('/predict/batch', response_model=list[PredictResponse])
    def predict_batch(req: BatchRequest):
        if len(req.items) > cfg.max_batch or req.workers > (os.cpu_count() or 1):
            raise HTTPException(422, 'batch or worker count exceeds limit')
        texts = [x.text for x in req.items]
        if any(len(x) > cfg.max_text_length for x in texts):
            raise HTTPException(422, 'text too long')
        return app.state.service.batch(texts, req.workers, req.backend)
