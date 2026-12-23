"""Mobil API'nin girdi denetimi ve yanit bicimi."""
from __future__ import annotations

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app import api as api_mod
from app import demo

KOD = "def topla(a, b):\n    sonuc = a + b\n    return sonuc\n"


class SahteTopluluk:
    threshold = 0.6

    def __init__(self, prob):
        self.prob = prob

    def predict_proba(self, codes):
        return np.array([self.prob] * len(codes))


class SahteDonusturucu:
    def explain_one(self, code, num_features, num_samples):
        return {"units": ["def", " ", "topla"], "unit_weights": [0.2, 0.0, -0.1]}


@pytest.fixture
def client(monkeypatch):
    import tez.xgb_model
    monkeypatch.setattr(demo, "is_ensemble_available", lambda: True)
    monkeypatch.setattr(demo, "is_codebert_available", lambda: True)
    monkeypatch.setattr(demo, "get_ensemble_detector", lambda: SahteTopluluk(0.9))
    monkeypatch.setattr(demo, "get_codebert_detector", lambda: SahteDonusturucu())
    monkeypatch.setattr(tez.xgb_model, "explain_one",
                        lambda code, top: [("satir_sayisi", 3.0, 0.4)])
    return TestClient(api_mod.api)


@pytest.mark.parametrize("prob,beklenen", [(0.9, "ai"), (0.1, "insan"), (0.62, "belirsiz")])
def test_karar_esige_gore_uc_sinif(client, monkeypatch, prob, beklenen):
    monkeypatch.setattr(demo, "get_ensemble_detector", lambda: SahteTopluluk(prob))
    body = client.post("/analyze", json={"code": KOD}).json()
    assert body["karar"] == beklenen
    assert body["ai_olasiligi"] == pytest.approx(prob)
    assert body["ozellikler"][0]["ozellik"] == "satir_sayisi"


def test_cok_ogeli_kodda_uyari_doner(client):
    body = client.post("/analyze", json={"code": "import os\n\n" + KOD}).json()
    assert any("topla" in n for n in body["uyarilar"])


@pytest.mark.parametrize("kod", ["", "def (:", "x = 1\n", "#" * (api_mod.MAX_CHARS + 1)])
def test_gecersiz_girdi_422(client, kod):
    res = client.post("/analyze", json={"code": kod})
    assert res.status_code == 422
    assert isinstance(res.json()["detail"], str)


def test_lime_parcalari_sirayi_korur(client):
    body = client.post("/explain", json={"code": KOD}).json()
    assert [p["metin"] for p in body["parcalar"]] == ["def", " ", "topla"]
    assert body["parcalar"][2]["agirlik"] == pytest.approx(-0.1)


def test_model_yoksa_503(client, monkeypatch):
    monkeypatch.setattr(demo, "is_ensemble_available", lambda: False)
    assert client.post("/analyze", json={"code": KOD}).status_code == 503
