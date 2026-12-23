import json
import math

from tez.paths import ROOT
from tez.stylometry import (
    STYLE_FEATURES, STYLE_LABELS, bin_index, lean, lex, style_features,
)

ORNEK = '''def f(a: int, b="x") -> str:
    if a is not None:
        return "%s" % a

    return f"{b}".format()
'''


def test_ozellik_sirasi_ve_etiketler():
    assert list(style_features(ORNEK)) == STYLE_FEATURES
    assert set(STYLE_LABELS) == set(STYLE_FEATURES)


def test_ornek_degerler():
    f = style_features(ORNEK)
    assert f["satir_sayisi"] == 4
    assert f["girinti_derinligi_max"] == 2
    assert f["tip_ipucu_var"] == 1
    assert f["fstring_var"] == 1
    assert f["eski_bicimlendirme_var"] == 1
    assert f["is_none_var"] == 1
    # Adlar: f, a, int, b, str, a, a, format -> 6 farkli / 8 toplam
    assert f["ad_cesitliligi"] == 6 / 8
    assert f["ad_uzunlugu_ort"] == 15 / 6


def test_dizge_ici_ad_ve_yorum_sayilmaz():
    toks = lex("x = 'is None' # y is None\n")
    assert [t["kind"] for t in toks] == ["name", "op", "str", "comment"]
    assert style_features("def f():\n    return 'a is None'\n")["is_none_var"] == 0


def test_girinti_parantez_ve_devam_satirlarini_saymaz():
    code = "def f(a,\n        b):\n    x = [1,\n            2]\n    return a + \\\n            b\n"
    assert style_features(code)["girinti_derinligi_max"] == 1


def test_tipsiz_imza_ve_varsayilan_sozluk():
    assert style_features("def f(self, a={'k': 1}):\n    pass\n")["tip_ipucu_var"] == 0


def test_bos_ve_bozuk_kod_sonlu():
    for code in ("", "\n\n", "def f():\n    return 'kirik\n"):
        assert all(math.isfinite(v) for v in style_features(code).values())


def test_kutu_ve_yon():
    assert bin_index([1.0, 2.0], 0.5) == 0
    assert bin_index([1.0, 2.0], 1.0) == 1
    assert bin_index([1.0, 2.0], 5.0) == 2
    assert lean(0.7) == "ai" and lean(0.3) == "insan" and lean(0.5) == "notr"


def test_mobil_fixture_ile_uyumlu():
    path = ROOT / "mobile" / "test" / "fixtures" / "stil.jsonl"
    with open(path, encoding="utf-8") as fh:
        rows = [json.loads(line) for line in fh if line.strip()][:50]
    for rec in rows:
        assert style_features(rec["code"]) == rec["ozellik"]
