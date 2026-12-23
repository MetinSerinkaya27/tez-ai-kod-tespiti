"""Mobil "Stil profili" icin referans dagilimlarini ve esitlik fixture'ini uretir.

Egitim bolmesindeki (train) insan ve AI kodlari icin her sozcuksel stil
ozelliginin ceyrekliklerini, ortalamasini, tek basina AUC degerini ve
deger kutularindaki AI payini hesaplar; mobile/assets/stil/referans.json'a yazar.
Ayrica TypeScript portunun Python ile ayni sonucu verdigini olcmek icin
mobile/test/fixtures/stil.jsonl dosyasini yazar (mobile/test/stylometry.ts okur).
Calistirma: uv run python scripts/17_stil_referans.py
"""
from __future__ import annotations

import json
import random

import numpy as np
from sklearn.metrics import roc_auc_score

from tez.normalize import canonical_spacing
from tez.dataset import load_jsonl, write_jsonl
from tez.paths import ROOT, SEED, TRAIN_JSONL, VAL_JSONL
from tez.stylometry import (
    LEAN_HIGH, LEAN_LOW, STYLE_FEATURES, STYLE_LABELS, bin_index, lean, style_features,
)

OUT = ROOT / "mobile" / "assets" / "stil" / "referans.json"
FIXTURE = ROOT / "mobile" / "test" / "fixtures" / "stil.jsonl"
N_FIXTURE = 300
QUANTILES = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]

# Python ile TypeScript'in farkli davranabilecegi kenar durumlar.
EDGE_CASES = [
    "def f(a, b):\n    return a + \\\n        b\n",
    "def f(a):\n    s = 'x\\\n  y'\n    if a:\n        return \"q\\\"\" + s\n",
    "def f(x):\n\tif x:\n\t\treturn 1\n\treturn 2\n",
    "def f(x):\r\n    y = x\r\n\r\n    return y\r\n",
    'def f():\n    s = """a\n        b\n    c"""\n    if s:\n        return s\n',
    "def f():\n    return 'kirik\n",
    "def f(s):\n    return s + '\U0001F600 emoji \u00e7\u0131' + r'\\d+'\n",
    "def f(self, *args, x: int = 1, **kw) -> None:\n    print(f'{x!r}')\n",
    "def f(a=lambda y: y, b={'k': 1}):\n    return a is None or b is not  None\n",
    "def f(v):\n    return '%d' % v, '{}'.format(v), u'x', rb'y', Fr'{v}'\n",
    "def f(\n    a,\n    b,\n):\n    x = [\n        a,\n            b]\n    return x\n",
    "async def g(\u00e7ok, x1, _):\n    await x1\n    return 0x1F + 1e-5 + .5j\n",
    "",
    "\n\n",
    "def f(): pass\n",
]


def _stats(v: np.ndarray) -> dict[str, float]:
    return {
        "q25": round(float(np.percentile(v, 25)), 4),
        "medyan": round(float(np.median(v)), 4),
        "q75": round(float(np.percentile(v, 75)), 4),
        "ort": round(float(v.mean()), 4),
        "var_payi": round(float((v > 0).mean()), 4),
    }


def _matrix(records: list[dict]) -> np.ndarray:
    # Uygulama ozellikleri prepareCode ciktisinda (bosluk kanonlastirmasi dahil) hesaplar.
    rows = (style_features(canonical_spacing(r["code"])) for r in records)
    return np.array([[f[k] for k in STYLE_FEATURES] for f in rows])


def build_reference(train: list[dict], val: list[dict]) -> dict:
    x = _matrix(train)
    y = np.array([r["label"] for r in train])
    xv = _matrix(val)
    yv = np.array([r["label"] for r in val])
    feats = []
    for j, name in enumerate(STYLE_FEATURES):
        v = x[:, j]
        cuts = sorted({round(float(c), 6) for c in np.quantile(v, QUANTILES)})
        bins = np.array([bin_index(cuts, float(a)) for a in v])
        ai_share = []
        for b in range(len(cuts) + 1):
            mask = bins == b
            # Laplace yumusatmasi: bos kutu 0.5 (notr) olur.
            ai_share.append(round(float((y[mask].sum() + 1) / (mask.sum() + 2)), 4))
        label, kind = STYLE_LABELS[name]
        feats.append({
            "ad": name,
            "etiket": label,
            "tur": kind,
            "auc": round(float(roc_auc_score(y, v)), 4),
            "auc_val": round(float(roc_auc_score(yv, xv[:, j])), 4),
            "insan": _stats(v[y == 0]),
            "ai": _stats(v[y == 1]),
            "kesimler": cuts,
            "ai_payi": ai_share,
        })
    return {
        "aciklama": "Egitim bolmesinde (train) sozcuksel stil ozellikleri; "
                    "scripts/17_stil_referans.py uretir.",
        "n_insan": int((y == 0).sum()),
        "n_ai": int((y == 1).sum()),
        "esik_insan": LEAN_LOW,
        "esik_ai": LEAN_HIGH,
        "ozellikler": feats,
    }


def build_fixture(train: list[dict], ref: dict) -> list[dict]:
    rng = random.Random(SEED)
    sample = rng.sample(train, N_FIXTURE - len(EDGE_CASES))
    codes = [r["code"] for r in sample] + EDGE_CASES
    out = []
    for c in codes:
        f = style_features(c)
        yon = {o["ad"]: lean(o["ai_payi"][bin_index(o["kesimler"], f[o["ad"]])])
               for o in ref["ozellikler"]}
        out.append({"code": c, "ozellik": f, "yon": yon})
    return out


def main() -> None:
    train = load_jsonl(TRAIN_JSONL)
    val = load_jsonl(VAL_JSONL)
    ref = build_reference(train, val)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "w", encoding="utf-8", newline="\n") as f:
        json.dump(ref, f, ensure_ascii=False, indent=1)
        f.write("\n")
    write_jsonl(FIXTURE, build_fixture(train, ref))

    print(f"insan={ref['n_insan']} ai={ref['n_ai']} -> {OUT.relative_to(ROOT)}")
    print(f"{'ozellik':24s} {'auc':>6s} {'auc_val':>7s} {'insan_med':>9s} {'ai_med':>7s}"
          f" {'insan_var':>9s} {'ai_var':>7s}")
    for o in ref["ozellikler"]:
        print(f"{o['ad']:24s} {o['auc']:6.3f} {o['auc_val']:7.3f} {o['insan']['medyan']:9.3f}"
              f" {o['ai']['medyan']:7.3f} {o['insan']['var_payi']:9.3f} {o['ai']['var_payi']:7.3f}")
    print(f"fixture: {N_FIXTURE} kod -> {FIXTURE.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
