"""Mobil uygulamanin kullandigi HTTP API.

Model bu bilgisayarda calisir; telefon koda karsilik karari ve aciklamayi alir.
Karar demo ile ayni toplulugun, aciklamalar ayni SHAP ve LIME kodunun ciktisidir.

Calistirma: uv run python -m uvicorn app.api:api --host 127.0.0.1 --port 8000
"""
from __future__ import annotations

import threading
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from app import demo
from tez.feature_labels import feature_label

MAX_CHARS = 20_000
MAX_FEATURES = 10
LIME_SAMPLES = 300


@asynccontextmanager
async def lifespan(_: FastAPI):
    # Modeller ilk istekte yuklenseydi o istek yaklasik 40 sn surerdi.
    if demo.is_ensemble_available():
        demo.get_ensemble_detector()
    if demo.is_codebert_available():
        demo.get_codebert_detector()
    yield


api = FastAPI(title="AI kod tespiti", lifespan=lifespan)
# GPU tek; ayni anda gelen istekler bellegi tasirmasin diye sirayla islenir.
_gpu = threading.Lock()


class CodeIn(BaseModel):
    code: str


def _prepare(code: str) -> tuple[str, list[str]]:
    """Girdiyi denetler; gecersizse 422 ile kullaniciya gosterilecek mesaji dondurur."""
    if len(code) > MAX_CHARS:
        raise HTTPException(422, f"Kod en fazla {MAX_CHARS} karakter olabilir.")
    valid, message = demo.validate_code(code)
    if not valid:
        raise HTTPException(422, message)
    return demo.prepare_code(code)


@api.get("/health")
def health() -> dict:
    return {"durum": "hazir", "model": demo.is_ensemble_available()}


@api.post("/analyze")
def analyze(item: CodeIn) -> dict:
    """Genel karar ve en etkili stilometri ozellikleri (SHAP)."""
    if not demo.is_ensemble_available():
        raise HTTPException(503, "Topluluk modeli bulunamadi.")
    code, notes = _prepare(item.code)
    start = time.perf_counter()
    with _gpu:
        det = demo.get_ensemble_detector()
        prob = float(det.predict_proba([code])[0])
    threshold = float(det.threshold)

    from tez.xgb_model import explain_one
    features = [{"ozellik": name, "ad": feature_label(name), "deger": float(value),
                 "shap": float(shap)}
                for name, value, shap in explain_one(code, top=MAX_FEATURES)]
    return {
        "karar": demo.decide(prob, threshold),
        "ai_olasiligi": prob,
        "esik": threshold,
        "uyarilar": notes,
        "ozellikler": features,
        "sure_sn": round(time.perf_counter() - start, 3),
    }


@api.post("/explain")
def explain(item: CodeIn) -> dict:
    """Kod parcalarinin karara etkisi (LIME); birkac saniye surdugu icin ayri istek."""
    if not demo.is_codebert_available():
        raise HTTPException(503, "Transformer modeli bulunamadi.")
    code, _ = _prepare(item.code)
    start = time.perf_counter()
    with _gpu:
        exp = demo.get_codebert_detector().explain_one(
            code, num_features=MAX_FEATURES, num_samples=LIME_SAMPLES)
    return {
        "parcalar": [{"metin": text, "agirlik": float(weight)}
                     for text, weight in zip(exp["units"], exp["unit_weights"])],
        "sure_sn": round(time.perf_counter() - start, 3),
    }
