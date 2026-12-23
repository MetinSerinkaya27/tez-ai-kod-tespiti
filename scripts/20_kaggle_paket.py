"""Kaggle'da cok dilli UniXcoder egitimi icin tek zip paketi hazirlar.

Icerik (yalnizca egitim + kalibrasyon icin gerekenler):
  src/tez/*.py                      ortak kod (05 ve 05b bunlari kullanir)
  scripts/05_train_codebert.py      egitim / degerlendirme
  scripts/05b_calibrate.py          sicaklik (Platt) kalibrasyonu
  data/processed_cok_dil/*.jsonl    train/val/test (scripts/19_cok_dil_veri.py ciktisi)
  KAGGLE_PAKET.json                 manifest (dosya listesi, satir sayilari); not defteri
                                    paketin kokunu bu dosyayla bulur

Model agirligi, gizli anahtar, log ya da kisisel dosya konmaz. pyproject/uv gerekmez:
Kaggle'da PYTHONPATH=src ile calisir.

Kullanim: uv run python scripts/20_kaggle_paket.py
Cikti:    outputs/kaggle/tez_cok_dil.zip  (Kaggle'da "New Dataset" ile yuklenir)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import zipfile
from datetime import datetime, timezone
from pathlib import Path

from tez.paths import DATA, OUTPUTS, ROOT

PAKET_KOK = "tez_cok_dil"
VERI = DATA / "processed_cok_dil"
BETIKLER = ("05_train_codebert.py", "05b_calibrate.py")
BOLMELER = ("train", "val", "test")


def dosyalar() -> list[tuple[Path, str]]:
    """(yerel yol, zip icindeki yol) listesi; eksik dosyada acik hata verir."""
    out: list[tuple[Path, str]] = []
    for p in sorted((ROOT / "src" / "tez").glob("*.py")):
        out.append((p, f"src/tez/{p.name}"))
    for ad in BETIKLER:
        p = ROOT / "scripts" / ad
        if not p.exists():
            sys.exit(f"{p} bulunamadi.")
        out.append((p, f"scripts/{ad}"))
    for b in BOLMELER:
        p = VERI / f"{b}.jsonl"
        if not p.exists():
            sys.exit(f"{p} bulunamadi; once scripts/19_cok_dil_veri.py calistirilmali.")
        out.append((p, f"data/processed_cok_dil/{b}.jsonl"))
    return out


def veri_ozeti(path: Path) -> dict:
    """Satir sayisi ve dil x etiket dagilimi (manifest icin)."""
    n, dagilim = 0, {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            n += 1
            k = f"{r.get('lang', '?')}:{r['label']}"
            dagilim[k] = dagilim.get(k, 0) + 1
    return {"satir": n, "dil_etiket": dict(sorted(dagilim.items()))}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blok in iter(lambda: f.read(1 << 20), b""):
            h.update(blok)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=OUTPUTS / "kaggle" / "tez_cok_dil.zip")
    args = ap.parse_args()

    liste = dosyalar()
    manifest = {
        "olusturma": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "kok": PAKET_KOK,
        "dosyalar": {ic: {"bayt": p.stat().st_size, "sha256": sha256(p)} for p, ic in liste},
        "veri": {b: veri_ozeti(VERI / f"{b}.jsonl") for b in BOLMELER},
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out.with_suffix(".zip.tmp")
    with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for p, ic in liste:
            z.write(p, f"{PAKET_KOK}/{ic}")
        z.writestr(f"{PAKET_KOK}/KAGGLE_PAKET.json", json.dumps(manifest, ensure_ascii=False, indent=2))
    tmp.replace(args.out)

    for b, o in manifest["veri"].items():
        print(f"{b:<5} {o['satir']:>6} satir  {o['dil_etiket']}")
    print(f"{len(liste) + 1} dosya -> {args.out}")
    print(f"zip boyutu: {args.out.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
