
from contextlib import asynccontextmanager

from fastapi import FastAPI, Path, Request
from fastapi.responses import Response
from prometheus_client import Counter, Histogram, generate_latest, CONTENT_TYPE_LATEST

from recommender import Recommender


# Метрики работы сервиса
REQUESTS = Counter(
    "recommendation_requests_total",
    "Количество запросов рекомендаций",
    ["strategy"]
)

LATENCY = Histogram(
    "recommendation_latency_seconds",
    "Время формирования рекомендаций"
)


# Загружаем модель при запуске сервиса
@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.recommender = Recommender()
    yield


app = FastAPI(title="RetailRocket Recommender API", lifespan=lifespan)


@app.get("/recommendations/{visitorid}")
def recommendations(request: Request, visitorid: int = Path(ge=0)):
    model = request.app.state.recommender

    strategy = "personalized" if visitorid in model.users.index else "cold_start"

    REQUESTS.labels(strategy=strategy).inc()

    with LATENCY.time():
        items = model.recommend(visitorid)

    return {
        "visitorid": visitorid,
        "recommendations": items,
        "strategy": strategy
    }


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/metrics")
def metrics():
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)
