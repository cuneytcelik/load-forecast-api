"""HTTP service around the forecast model. Start with: uvicorn app:app"""

from contextlib import asynccontextmanager
from datetime import datetime
from typing import Annotated

from fastapi import FastAPI
from pydantic import BaseModel, Field

from data import make_load
from model import evaluate, fit, forecast

Temperature = Annotated[float, Field(ge=-50, le=60)]


class ForecastRequest(BaseModel):
    temperatures: list[Temperature] = Field(min_length=1, max_length=24, description="One value per hour, in °C")


class Hour(BaseModel):
    ts: datetime
    load_mw: float


@asynccontextmanager
async def lifespan(app: FastAPI):
    history = make_load()
    app.state.history = history
    app.state.metrics = evaluate(history)
    app.state.model = fit(history)
    yield


app = FastAPI(title="Load forecast", lifespan=lifespan)


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.get("/metrics")
def metrics() -> dict:
    """Error of the model and of the baseline on the last 28 days."""
    return app.state.metrics


@app.post("/forecast")
def make_forecast(request: ForecastRequest) -> list[Hour]:
    result = forecast(app.state.model, app.state.history, request.temperatures)
    return [Hour(**row) for row in result.to_dict("records")]
