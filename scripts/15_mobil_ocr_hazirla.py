"""Telefondaki kod okuma icin PaddleOCR tanima modelini hazirlar (PP-OCRv6 small).

ML Kit satirlarin yerini bulur, her satiri bu model okur. Telefon fotografi satirlarinda
(data/ocr_gercek, 20 satir) karakter hata orani: PP-OCRv4 %4.8, koda ozel sifirdan egitilen
CRNN (16_ocr_egit.py) %15, PP-OCRv6 small %1.2. Model ve karakter listesi RapidOCR
paketinden alinir (PaddleOCR, Apache 2.0).
Cikti: mobile/assets/ocr/rec.onnx, mobile/assets/ocr/keys.json
Calistirma: uv run --with rapidocr python scripts/15_mobil_ocr_hazirla.py
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import onnxruntime as ort
import rapidocr

from tez.paths import ROOT

MODEL = Path(rapidocr.__file__).parent / "models" / "PP-OCRv6_rec_small.onnx"
OUT = ROOT / "mobile" / "assets" / "ocr"


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    shutil.copy2(MODEL, OUT / "rec.onnx")
    chars = ort.InferenceSession(str(MODEL)).get_modelmeta().custom_metadata_map["character"]
    # CTC: 0 bos sinif, sonra modelin karakterleri, en sonda bosluk.
    keys = chars.split("\n") + [" "]
    (OUT / "keys.json").write_text(json.dumps(keys, ensure_ascii=False), encoding="utf-8")
    print(f"Yazildi -> {OUT} ({len(keys)} karakter, {MODEL.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
