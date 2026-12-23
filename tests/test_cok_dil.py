"""Java/JavaScript/C++ kod temizligi (tez.cok_dil)."""
import pytest

from tez.cok_dil import normalize_c_benzeri, yorumlari_sil


def test_satir_ve_blok_yorumlari_silinir():
    kod = (
        "// baslik yorumu\n"
        "int topla(int a, int b) { /* satir ici */\n"
        "    /* cok\n"
        "       satirli */\n"
        "    return a + b; // sonuc\n"
        "}\n"
    )
    assert normalize_c_benzeri(kod, "cpp") == "int topla(int a, int b) {\n    return a + b;\n}\n"


def test_string_icindeki_yorum_isaretleri_korunur():
    kod = 'String url = "http://ornek.com/*x*/";\nchar c = \'/\';\n'
    assert normalize_c_benzeri(kod, "java") == kod


def test_js_sablon_ve_regex_korunur():
    kod = "const s = `a // b ${x}`;\nconst r = /\\/\\/[a-z]+/g; // yorum\nreturn s.match(r);\n"
    assert normalize_c_benzeri(kod, "javascript") == (
        "const s = `a // b ${x}`;\nconst r = /\\/\\/[a-z]+/g;\nreturn s.match(r);\n")


def test_js_bolme_regex_sanilmaz():
    # a / b / c bir bolme ifadesidir; regex sanilirsa arkasindaki yorum silinmezdi.
    assert yorumlari_sil("x = a / b / c; // y\n", "javascript") == "x = a / b / c; \n"


def test_ortak_girinti_ve_sekmeler():
    kod = "\n\n\tif (x) {\n\t\ty();\n\t}\n\n"
    assert normalize_c_benzeri(kod, "java") == "if (x) {\n    y();\n}\n"


def test_dengesiz_parantez_gecersiz():
    assert normalize_c_benzeri("void f() {\n  g(;\n", "cpp") is None


def test_yalniz_yorum_gecersiz():
    assert normalize_c_benzeri("// sadece yorum\n/* ve bu */\n", "java") is None


def test_python_icin_kullanilmaz():
    with pytest.raises(ValueError):
        normalize_c_benzeri("def f(): pass\n", "python")
