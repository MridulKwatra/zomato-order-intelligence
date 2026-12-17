"""FastAPI service. Run: uvicorn app.main:app --host 0.0.0.0 --port 8000"""
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request

from app.schemas import OrderRequest, SupportRequest
from app.serving import Service
from mlops.monitoring import METRICS

PREDICT_PATHS = {"/predict/eta", "/predict/cancel-risk", "/support/ask"}


@asynccontextmanager
async def lifespan(app):
    app.state.service = Service()          # models are loaded once, at start-up
    yield


app = FastAPI(title="Zomato Order Intelligence API", version="1.0", lifespan=lifespan)


@app.middleware("http")
async def count_errors(request: Request, call_next):
    response = await call_next(request)
    if request.url.path in PREDICT_PATHS and response.status_code >= 400:
        METRICS.error()
    return response


@app.get("/")
def root():
    return {"message": "Welcome to the Zomato Order Intelligence API. See /docs for the endpoints."}


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/info")
def info(request: Request):
    return request.app.state.service.info()


@app.get("/metrics")
def metrics():
    return METRICS.snapshot()


@app.post("/predict/eta")
def predict_eta(body: OrderRequest, request: Request):
    return request.app.state.service.predict_eta(body.model_dump())


@app.post("/predict/cancel-risk")
def predict_cancel(body: OrderRequest, request: Request):
    return request.app.state.service.predict_cancel(body.model_dump())


@app.post("/support/ask")
def support_ask(body: SupportRequest, request: Request):
    return request.app.state.service.support_ask(body.question)
