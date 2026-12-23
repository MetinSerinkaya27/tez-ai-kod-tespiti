import ast

from tez.normalize import extract_function, function_header, normalize_code


def test_docstring_ve_yorumlar_silinir():
    code = '''
def f(x):
    """Aciklama."""
    # tek basina yorum
    y = x + 1  # satir sonu yorumu
    return y
'''
    out = normalize_code(code)
    assert out == "def f(x):\n    y = x + 1\n    return y\n"


def test_yalnizca_docstring_olan_govde_pass_olur():
    code = 'def f():\n    """Sadece doc."""\n'
    out = normalize_code(code)
    assert out == "def f():\n    pass\n"
    ast.parse(out)


def test_cok_satirli_docstring_ve_sinif():
    code = '''
class A:
    """Sinif

    dokumani.
    """
    def m(self):
        """Metot."""
        return 1
'''
    out = normalize_code(code)
    assert '"""' not in out
    assert "return 1" in out


def test_string_icindeki_diyez_korunur():
    out = normalize_code('def f():\n    return "#etiket"\n')
    assert '"#etiket"' in out


def test_bos_satirlar_teke_iner():
    out = normalize_code("a = 1\n\n\n\nb = 2\n")
    assert out == "a = 1\n\nb = 2\n"


def test_gecersiz_kod_none_doner():
    assert normalize_code("def f(:\n") is None


def test_markdown_blogundan_fonksiyon_cikarilir():
    text = "Iste cozum:\n```python\nimport os\n\n@dec\ndef g(a):\n    return a\n```\nUmarim yardimci olur."
    assert extract_function(text, "g") == "def g(a):\n    return a\n"


def test_csn_metot_girintisi_duzeltilir():
    code = "def m(self, a,\n          b):\n        if a:\n            return b\n        return a\n"
    out = normalize_code(code)
    assert out == "def m(self, a,\n      b):\n    if a:\n        return b\n    return a\n"


def test_iki_bosluk_girinti_korunur():
    code = "def f(a):\n  if a:\n    return 1\n  return 2\n"
    assert normalize_code(code) == code


def test_sinif_icindeki_metot_cikarilir():
    text = "class K:\n    def h(self):\n        return 2\n"
    assert extract_function(text, "h") == "def h(self):\n    return 2\n"


def test_fonksiyon_yoksa_none():
    assert extract_function("sadece metin") is None


def test_function_header():
    code = 'def f(a,\n      b):\n    """Topla."""\n    return a + b\n'
    sig, doc = function_header(code)
    assert sig == "def f(a,\n      b):"
    assert doc == "Topla."


def test_function_header_docstring_yoksa_none():
    assert function_header("def f():\n    return 1\n") is None


# --- kanonik bosluklar (OCR bosluk hatalarina dayaniklilik) ---------------

import pytest  # noqa: E402

from tez.normalize import canonical_spacing  # noqa: E402


@pytest.mark.parametrize("src, want", [
    ("x=-1\n", "x = -1\n"),
    ("f(a ,b ,c = 1 , *args,**kw)\n", "f(a, b, c=1, *args, **kw)\n"),
    ("def f(a:int=1, b = 2, *, c:Dict[str,int]=None)->int:\n    pass\n",
     "def f(a: int = 1, b=2, *, c: Dict[str, int] = None) -> int:\n    pass\n"),
    ("y = a[1:-1] + a[ :: -1] + a[i+1 :] + a[:, 0]\n",
     "y = a[1:-1] + a[::-1] + a[i + 1:] + a[:, 0]\n"),
    ("d = { 'a' : 1, **e }\n", "d = {'a': 1, **e}\n"),
    ("z = lambda x,y=2 : x+y\n", "z = lambda x, y=2: x + y\n"),
    ("@ app.route( '/' )\ndef f(): pass\n", "@app.route('/')\ndef f(): pass\n"),
    ("from ..a import b\n", "from ..a import b\n"),
    ("if not(x) : return -1\n", "if not (x): return -1\n"),
    ("n = 1e-5 + 0x1e-5 + .5\n", "n = 1e-5 + 0x1e - 5 + .5\n"),
    ("foo(a)[0] . bar (1) . baz\n", "foo(a)[0].bar(1).baz\n"),
    ("a=b if c else-d\n", "a = b if c else -d\n"),
])
def test_kanonik_bosluk_ornekleri(src, want):
    assert canonical_spacing(src) == want


def test_kanonik_bosluk_metinlere_ve_girintiye_dokunmaz():
    code = ("def f(a):\n    s = 'a ,b'  +f\"{a , b}\"\n    t = '''x ,\n  y'''\n"
            "    return g(a,\n             b)  \n")
    out = canonical_spacing(code)
    assert out == ("def f(a):\n    s = 'a ,b' + f\"{a , b}\"\n    t = '''x ,\n  y'''\n"
                   "    return g(a,\n             b)\n")
    assert ast.dump(ast.parse(out)) == ast.dump(ast.parse(code))


def test_kanonik_bosluk_ocr_hatasini_geri_alir():
    temiz = "def f(d, k):\n    return d.get(k, None) or [x * 2 for x in d[k:]]\n"
    bozuk = "def f(d,k):\n    return d.get (k,None)or[x*2 for x in d[k :]]\n"
    assert canonical_spacing(bozuk) == canonical_spacing(temiz)
    assert canonical_spacing(canonical_spacing(temiz)) == canonical_spacing(temiz)
