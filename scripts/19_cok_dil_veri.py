"""Cok dilli veri seti: mevcut Python verisi + DroidCollection'dan Java, JavaScript, C++.

Python kismi data/processed'daki bolmelerin aynisidir (uygulamayla ayni olsun diye bosluk
kanonlastirmasi uygulanir). Diger diller yalnizca DroidCollection'dan gelir:
- egitim/dogrulama: Droid egitim bolumu (train-*.parquet); depo bilgisi olmadigi icin dogrulama,
  kod ozetine gore sabit tohumla ayrilir,
- test: Droid test bolumu (test.parquet); egitim/dogrulamada gecen kodlar atilir.
Etiketler 03d ile ayni: HUMAN_GENERATED=0; MACHINE_GENERATED ve _ADVERSARIAL=1 (MACHINE_REFINED
belirsiz oldugu icin alinmaz). Her dil ve bolmede insan/AI sayisi esitlenir.

Not: diger dillerde egitim ve test ayni veri setinden gelir; Python'daki bagimsiz gercek dunya
testi yoktur. Bu dillerin sonuclari bu nedenle iyimser yorumlanmalidir.

Kullanim:
    uv run python scripts/19_cok_dil_veri.py             # data/processed_cok_dil/{train,val,test}.jsonl
    uv run python scripts/19_cok_dil_veri.py --fixture   # mobil esitlik testi ornekleri
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import Counter

import pandas as pd

from tez.cok_dil import DROID_DIL, normalize_c_benzeri
from tez.dataset import load_jsonl, write_jsonl
from tez.normalize import canonical_spacing
from tez.paths import DATA, PROCESSED, ROOT, SEED

DROID = DATA / "external" / "droid"
OUT = DATA / "processed_cok_dil"
FIXTURE = ROOT / "mobile" / "test" / "fixtures" / "cok_dil.jsonl"
LABELS = {"HUMAN_GENERATED": 0, "MACHINE_GENERATED": 1, "MACHINE_GENERATED_ADVERSARIAL": 1}
MIN_SATIR, MAX_SATIR = 5, 80
EGITIM_SINIF = 5000   # dil basina, sinif basina
DOGRULAMA_SINIF = 500
TEST_SINIF = 1000


def _ozet(kod: str) -> str:
    return hashlib.sha1(kod.encode("utf-8")).hexdigest()[:12]


def _droid_oku(dosyalar) -> pd.DataFrame:
    parcalar = []
    for yol in dosyalar:
        df = pd.read_parquet(yol, columns=["Code", "Label", "Language", "Model_Family"])
        parcalar.append(df[df["Language"].isin(DROID_DIL) & df["Label"].isin(LABELS)])
    return pd.concat(parcalar, ignore_index=True)


def _temizle(df: pd.DataFrame, engel: set[str]) -> dict[str, list[dict]]:
    """Dil -> temizlenmis, tekrarsiz kayitlar."""
    sonuc: dict[str, list[dict]] = {d: [] for d in DROID_DIL.values()}
    gorulen = set(engel)
    for kod, etiket, dil_adi, aile in zip(df["Code"], df["Label"], df["Language"], df["Model_Family"]):
        dil = DROID_DIL[dil_adi]
        temiz = normalize_c_benzeri(kod, dil)
        if not temiz or not MIN_SATIR <= len(temiz.splitlines()) <= MAX_SATIR:
            continue
        anahtar = temiz.strip()
        if anahtar in gorulen:
            continue
        gorulen.add(anahtar)
        sonuc[dil].append({"code": temiz, "label": LABELS[etiket], "family": str(aile), "lang": dil})
    return sonuc


def _dengele(kayitlar: list[dict], n_sinif: int, rng: random.Random) -> list[dict]:
    insan = [r for r in kayitlar if r["label"] == 0]
    ai = [r for r in kayitlar if r["label"] == 1]
    rng.shuffle(insan)
    rng.shuffle(ai)
    n = min(len(insan), len(ai), n_sinif)
    return insan[:n] + ai[:n]


def _kayit(r: dict, bolme: str) -> dict:
    kimlik = f"{r['lang']}_{_ozet(r['code'])}"
    kaynak = "human" if r["label"] == 0 else f"droid:{r['family']}"
    return {"id": kimlik, "pair_id": kimlik, "code": r["code"], "label": r["label"],
            "repo": f"droid-{r['lang']}-{bolme}", "source": f"{r['lang']}:{kaynak}", "lang": r["lang"]}


def main() -> None:
    rng = random.Random(SEED)
    bolmeler: dict[str, list[dict]] = {"train": [], "val": [], "test": []}

    # Python: mevcut bolmeler, uygulamadaki gibi bosluk kanonlastirmasiyla.
    for bolme in bolmeler:
        for r in load_jsonl(PROCESSED / f"{bolme}.jsonl"):
            bolmeler[bolme].append({**r, "code": canonical_spacing(r["code"]), "lang": "python",
                                    "source": f"python:{r['source']}"})

    egitim_ham = _temizle(_droid_oku(sorted(DROID.glob("train-*.parquet"))), set())
    gorulen = {r["code"].strip() for d in egitim_ham.values() for r in d}
    test_ham = _temizle(_droid_oku([DROID / "test.parquet"]), gorulen)

    for dil in DROID_DIL.values():
        # Dogrulama: kod ozetinin ilk hanesine gore sabit ayrim (yaklasik %10).
        dogrulama = [r for r in egitim_ham[dil] if int(_ozet(r["code"])[0], 16) < 2]
        egitim = [r for r in egitim_ham[dil] if int(_ozet(r["code"])[0], 16) >= 2]
        for bolme, kayitlar, n in (("train", egitim, EGITIM_SINIF), ("val", dogrulama, DOGRULAMA_SINIF),
                                   ("test", test_ham[dil], TEST_SINIF)):
            secilen = _dengele(kayitlar, n, rng)
            bolmeler[bolme].extend(_kayit(r, bolme) for r in secilen)
            print(f"{dil:10s} {bolme:5s} ham {len(kayitlar):6d} -> {len(secilen)}")

    OUT.mkdir(parents=True, exist_ok=True)
    for bolme, kayitlar in bolmeler.items():
        rng.shuffle(kayitlar)
        write_jsonl(OUT / f"{bolme}.jsonl", kayitlar)
        sayim = Counter((r["lang"], r["label"]) for r in kayitlar)
        print(bolme, len(kayitlar), dict(sorted(sayim.items())))


def fixture() -> None:
    """Mobil TypeScript temizliginin Python ile ayni oldugunu gosterecek ornekler (gecersizler dahil)."""
    df = _droid_oku([DROID / "test.parquet"])
    rng = random.Random(SEED)
    satirlar = []
    for dil_adi, dil in DROID_DIL.items():
        kodlar = df[df["Language"] == dil_adi]["Code"].tolist()
        for kod in rng.sample(kodlar, 300):
            satirlar.append({"lang": dil, "code": kod, "beklenen": normalize_c_benzeri(kod, dil)})
    FIXTURE.parent.mkdir(parents=True, exist_ok=True)
    with open(FIXTURE, "w", encoding="utf-8") as f:
        for s in satirlar:
            f.write(json.dumps(s, ensure_ascii=False) + "\n")
    print(f"fixture: {len(satirlar)} kod -> {FIXTURE}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--fixture", action="store_true")
    args = ap.parse_args()
    fixture() if args.fixture else main()
