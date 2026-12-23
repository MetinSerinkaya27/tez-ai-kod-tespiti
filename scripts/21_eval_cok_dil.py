"""Kaggle'da egitilen cok dilli UniXcoder'in yerel degerlendirmesi (dil basina).

Once Kaggle ciktisi `unixcoder_cok_dil.zip` depo kokunde acilir (models/unixcoder_cok_dil/ ve
outputs/unixcoder_cok_dil/ olusur). Bu betik data/processed_cok_dil/test.jsonl uzerinde:
  - cok dilli modeli, kayitli (val'de secilmis, kalibre) esigiyle dil basina olcer,
  - karsilastirma icin yalniz Python ile egitilmis models/unixcoder'i ayni satirlarda olcer
    (Python disi diller onun icin sifir atis / gorulmemis dildir),
  - eski modelin kendi Python testindeki kayitli sonucunu (outputs/unixcoder/metrics.json) ekler.
Not: cok dilli testteki Python satirlari bosluk kanonlastirmali oldugu icin eski modelin burada
olculen Python sonucu kayitli sonuctan (AUC 0.938 / dogruluk 0.856) biraz farkli olabilir.

Ciktilar: outputs/cok_dil/sonuc.json, outputs/cok_dil/sonuc.md, outputs/cok_dil/tahminler.jsonl

Kullanim:
  uv run python scripts/21_eval_cok_dil.py
  uv run python scripts/21_eval_cok_dil.py --model-dir models/unixcoder_cok_dil --no-baseline
"""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np

from tez.codebert import CodeBertDetector
from tez.dataset import load_jsonl
from tez.metrics import compute_metrics, save_metrics
from tez.paths import DATA, MODELS, OUTPUTS, SEED

DILLER = ("python", "java", "javascript", "cpp")


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model-dir", type=Path, default=MODELS / "unixcoder_cok_dil")
    ap.add_argument("--baseline-dir", type=Path, default=MODELS / "unixcoder",
                    help="karsilastirma: yalniz Python ile egitilmis model")
    ap.add_argument("--no-baseline", action="store_true", help="eski modeli calistirma")
    ap.add_argument("--test", type=Path, default=DATA / "processed_cok_dil" / "test.jsonl")
    ap.add_argument("--out-dir", type=Path, default=OUTPUTS / "cok_dil")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--limit", type=int, default=0, help="yalnizca deneme: en fazla N test ornegi")
    return ap.parse_args()


def dil_basina(rows: list[dict], probs: np.ndarray, esik: float) -> dict:
    """'hepsi' + her dil icin metrikler (esik sabit; testte ayarlanmaz)."""
    y = np.array([r["label"] for r in rows])
    lang = np.array([r.get("lang", "?") for r in rows])
    out = {"hepsi": compute_metrics(y, probs, esik)}
    sirali = [d for d in DILLER if d in set(lang)] + sorted(set(lang) - set(DILLER))
    for d in sirali:
        out[d] = compute_metrics(y[lang == d], probs[lang == d], esik)
    return out


def olc(model_dir: Path, rows: list[dict], device: str, batch_size: int) -> tuple[np.ndarray, dict, dict]:
    if not (model_dir / "config.json").exists():
        raise SystemExit(f"{model_dir} bulunamadi; Kaggle ciktisi unixcoder_cok_dil.zip depo kokunde acilmali.")
    det = CodeBertDetector.from_dir(model_dir, device=device)
    t0 = time.perf_counter()
    probs = det.predict_proba([r["code"] for r in rows], batch_size)
    sn = time.perf_counter() - t0
    print(f"{model_dir.name}: {len(rows)} ornek, {sn:.0f} sn ({len(rows) / sn:.1f} ornek/sn), esik {det.threshold:.4f}",
          flush=True)
    bilgi = {"model_dir": model_dir.as_posix(), "threshold": det.threshold, "temperature": det.temperature,
             "calib_bias": det.bias, "best_epoch": det.config.get("best_epoch")}
    return probs, dil_basina(rows, probs, det.threshold), bilgi


def tablo(sonuc: dict) -> str:
    satirlar = ["| model | dil | n | AUC | dogruluk | kesinlik | duyarlilik | F1 |",
                "|---|---|---:|---:|---:|---:|---:|---:|"]
    for ad, blok in sonuc["modeller"].items():
        for dil, m in blok["metrikler"].items():
            satirlar.append(f"| {ad} | {dil} | {m['n']} | {m['roc_auc']:.4f} | {m['accuracy']:.4f} | "
                            f"{m['precision']:.4f} | {m['recall']:.4f} | {m['f1']:.4f} |")
    k = sonuc.get("eski_model_kayitli_python_testi")
    if k:
        satirlar += ["", f"Eski model, kendi Python testinde (kayitli, n={k['n']}): "
                         f"AUC {k['roc_auc']:.4f}, dogruluk {k['accuracy']:.4f}, F1 {k['f1']:.4f}."]
    return "\n".join(satirlar) + "\n"


def main() -> None:
    args = parse_args()
    rows = load_jsonl(args.test)
    if args.limit and len(rows) > args.limit:
        rows = random.Random(SEED).sample(rows, args.limit)
    print(f"test: {len(rows)} ornek, diller: "
          + ", ".join(f"{d}={sum(r.get('lang') == d for r in rows)}" for d in DILLER), flush=True)

    sonuc: dict = {"test": args.test.as_posix(), "n": len(rows), "modeller": {}}
    tahmin = {r["id"]: {"id": r["id"], "lang": r.get("lang"), "label": r["label"]} for r in rows}
    hedefler = [("cok_dil", args.model_dir)]
    if not args.no_baseline:
        hedefler.append(("yalniz_python", args.baseline_dir))
    for ad, d in hedefler:
        probs, metrik, bilgi = olc(d, rows, args.device, args.batch_size)
        sonuc["modeller"][ad] = {**bilgi, "metrikler": metrik}
        for r, p in zip(rows, probs):
            tahmin[r["id"]][f"prob_{ad}"] = float(p)

    kayitli = OUTPUTS / "unixcoder" / "metrics.json"
    if kayitli.exists():
        t = json.loads(kayitli.read_text(encoding="utf-8"))["test"]
        sonuc["eski_model_kayitli_python_testi"] = {k: t[k] for k in ("n", "roc_auc", "accuracy", "f1", "precision", "recall")}

    print(f"\n{'model':<14} {'dil':<11} {'n':>5} {'AUC':>7} {'dogruluk':>9} {'kesinlik':>9} {'duyarlilik':>11} {'F1':>7}")
    for ad, blok in sonuc["modeller"].items():
        for dil, m in blok["metrikler"].items():
            print(f"{ad:<14} {dil:<11} {m['n']:>5} {m['roc_auc']:>7.4f} {m['accuracy']:>9.4f} "
                  f"{m['precision']:>9.4f} {m['recall']:>11.4f} {m['f1']:>7.4f}")
    if "cok_dil" in sonuc["modeller"] and "yalniz_python" in sonuc["modeller"]:
        a = sonuc["modeller"]["cok_dil"]["metrikler"].get("python")
        b = sonuc["modeller"]["yalniz_python"]["metrikler"].get("python")
        if a and b:
            print(f"\nPython: cok dilli AUC {a['roc_auc']:.4f} / dogruluk {a['accuracy']:.4f}  vs  "
                  f"yalniz Python AUC {b['roc_auc']:.4f} / dogruluk {b['accuracy']:.4f}")
    k = sonuc.get("eski_model_kayitli_python_testi")
    if k:
        print(f"(eski modelin kayitli Python test sonucu: AUC {k['roc_auc']:.4f} / dogruluk {k['accuracy']:.4f})")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    save_metrics(args.out_dir / "sonuc.json", sonuc)
    (args.out_dir / "sonuc.md").write_text(tablo(sonuc), encoding="utf-8")
    with open(args.out_dir / "tahminler.jsonl", "w", encoding="utf-8") as f:
        for t in tahmin.values():
            f.write(json.dumps(t) + "\n")
    print(f"Yazildi -> {args.out_dir}")


if __name__ == "__main__":
    main()
