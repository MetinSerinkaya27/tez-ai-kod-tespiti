"""Kaynak kod normalizasyonu.

Modelin yuzeysel ipuclarini (docstring, yorum satiri, markdown cercevesi) degil,
kodun yapisal ve uslupsal ozelliklerini ogrenmesi icin her iki siniftaki kodlara
ayni temizlik uygulanir. Girinti, bosluk ve degisken isimleri korunur; bunlar
stilometrik sinyalin parcasidir.
"""
from __future__ import annotations

import ast
import io
import re
import textwrap
import tokenize
import warnings

_FENCE_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)

# Eski kodlardaki gecersiz kacis dizileri ("\i" gibi) icin uyarilari sustur.
warnings.filterwarnings("ignore", category=SyntaxWarning)

_FUNC_TYPES = (ast.FunctionDef, ast.AsyncFunctionDef)
_DOC_PARENTS = (ast.Module, ast.ClassDef, *_FUNC_TYPES)


def _docstring_node(node: ast.AST) -> ast.Expr | None:
    body = getattr(node, "body", None)
    if not body:
        return None
    first = body[0]
    if (
        isinstance(first, ast.Expr)
        and isinstance(first.value, ast.Constant)
        and isinstance(first.value.value, str)
    ):
        return first
    return None


def strip_docstrings(code: str) -> str:
    """Modul, sinif ve fonksiyon docstring'lerini satir duzeyinde siler."""
    tree = ast.parse(code)
    lines = code.splitlines()
    drop: set[int] = set()
    replace_with_pass: dict[int, str] = {}

    for node in ast.walk(tree):
        if not isinstance(node, _DOC_PARENTS):
            continue
        doc = _docstring_node(node)
        if doc is None:
            continue
        start, end = doc.lineno - 1, doc.end_lineno - 1
        # "def f(): '''doc'''" gibi tek satirlik tanimlara dokunma.
        if not isinstance(node, ast.Module) and doc.lineno == node.lineno:
            continue
        if len(node.body) == 1 and not isinstance(node, ast.Module):
            indent = lines[start][: len(lines[start]) - len(lines[start].lstrip())]
            replace_with_pass[start] = f"{indent}pass"
            drop.update(range(start + 1, end + 1))
        else:
            drop.update(range(start, end + 1))

    out = []
    for i, line in enumerate(lines):
        if i in replace_with_pass:
            out.append(replace_with_pass[i])
        elif i not in drop:
            out.append(line)
    return "\n".join(out) + "\n"


def strip_comments(code: str) -> str:
    """'#' yorumlarini siler; yalnizca yorum iceren satirlari tamamen kaldirir."""
    lines = code.splitlines()
    comment_cols: dict[int, int] = {}
    for tok in tokenize.generate_tokens(io.StringIO(code).readline):
        if tok.type == tokenize.COMMENT:
            row, col = tok.start
            comment_cols[row - 1] = col

    out = []
    for i, line in enumerate(lines):
        if i in comment_cols:
            kept = line[: comment_cols[i]].rstrip()
            if kept:
                out.append(kept)
        else:
            out.append(line)
    return "\n".join(out) + "\n"


def fix_first_line_indent(code: str) -> str:
    """Yalnizca ilk satiri sola yaslanmis fonksiyonlarin govdesini yeniden girintiler.

    CodeSearchNet metotlari kaynaktan kesilirken yalnizca "def" satirinin girintisi
    atilmis; govde ve cok satirli imza eski girintiyi tasir. Bu artik birakilirsa
    model uslup yerine veri kaynagini ogrenir.
    """
    tree = ast.parse(code)
    if len(tree.body) != 1 or not isinstance(tree.body[0], _FUNC_TYPES):
        return code
    fn = tree.body[0]
    lines = code.splitlines()
    body_col = fn.body[0].col_offset
    # Girinti birimi: govdedeki en kucuk pozitif ic ice girinti farki, yoksa 4.
    cols = sorted({
        n.col_offset for n in ast.walk(fn)
        if isinstance(n, ast.stmt) and n is not fn and n.col_offset > body_col
    })
    unit = cols[0] - body_col if cols else 4
    extra = body_col - unit
    if extra <= 0:
        return code
    out = [lines[0]]
    for line in lines[1:]:
        lead = len(line) - len(line.lstrip(" "))
        out.append(line[min(extra, lead):])
    fixed = "\n".join(out) + "\n"
    try:
        ast.parse(fixed)
    except SyntaxError:
        return code
    return fixed


def normalize_code(code: str) -> str | None:
    """Docstring ve yorumlari temizler. Sonuc parse edilemiyorsa None doner."""
    try:
        code = textwrap.dedent(code.replace("\r\n", "\n").expandtabs(4))
        code = fix_first_line_indent(code)
        code = strip_comments(strip_docstrings(code))
        # Ardisik bos satirlari teke indir; bastaki/sondaki bos satirlari at.
        code = re.sub(r"\n\s*\n(\s*\n)+", "\n\n", code).strip("\n") + "\n"
        ast.parse(code)
    except (SyntaxError, tokenize.TokenError, IndentationError, ValueError):
        return None
    return code


def extract_function(text: str, func_name: str | None = None) -> str | None:
    """LLM ciktisindan tek bir fonksiyon tanimini cikarir.

    Once ```python``` blogu aranir; bulunamazsa metnin tamami denenir. func_name
    verilirse o isimdeki fonksiyon, yoksa ilk ust duzey fonksiyon alinir.
    """
    candidates = _FENCE_RE.findall(text) or [text]
    for block in candidates:
        block = textwrap.dedent(block.replace("\r\n", "\n").expandtabs(4))
        try:
            tree = ast.parse(block)
        except SyntaxError:
            continue
        funcs = [n for n in tree.body if isinstance(n, _FUNC_TYPES)]
        # Sinif icinde metot olarak yazildiysa onu da kabul et.
        for cls in (n for n in tree.body if isinstance(n, ast.ClassDef)):
            funcs.extend(n for n in cls.body if isinstance(n, _FUNC_TYPES))
        if func_name:
            named = [f for f in funcs if f.name == func_name]
            funcs = named or funcs
        if not funcs:
            continue
        fn = funcs[0]
        # Dekoratorler atilir: CodeSearchNet kodlari dogrudan "def" ile basliyor.
        lines = block.splitlines()[fn.lineno - 1 : fn.end_lineno]
        return textwrap.dedent("\n".join(lines)) + "\n"
    return None


def function_header(code: str) -> tuple[str, str] | None:
    """Fonksiyonun imza satir(lar)ini ve docstring'ini dondurur."""
    code = textwrap.dedent(code.replace("\r\n", "\n").expandtabs(4))
    tree = ast.parse(code)
    funcs = [n for n in tree.body if isinstance(n, _FUNC_TYPES)]
    if len(funcs) != 1:
        return None
    fn = funcs[0]
    doc = _docstring_node(fn)
    if doc is None or doc.lineno == fn.lineno:
        return None
    lines = code.splitlines()
    signature = "\n".join(lines[fn.lineno - 1 : doc.lineno - 1])
    return signature, (ast.get_docstring(fn) or "").strip()


# ---------------------------------------------------------------------------
# Kanonik bosluklar
# ---------------------------------------------------------------------------
# Fotograftan OCR ile okunan kodda virgul ve operator cevresindeki bosluklar sik
# sik kaybolur ya da fazladan eklenir; tek bir eksik bosluk modelin kararini
# degistirebiliyordu. canonical_spacing her satiri, metin sabitlerine ve girintiye
# dokunmadan, PEP8'e yakin tek bir bicime getirir. Telefondaki karsiligi
# mobile/src/normalize.ts (canonicalSpacing); iki uygulama karakteri karakterine
# ayni olmalidir, bu yuzden Python tokenize yerine elle yazilmis bir tarayici kullanilir.

_KEYWORDS = frozenset((
    "and as assert async await break class continue def del elif else except finally "
    "for from global if import in is lambda nonlocal not or pass raise return try "
    "while with yield").split())
_STRING_PREFIXES = frozenset(("r", "u", "b", "f", "br", "rb", "fr", "rf"))
_OPS3 = ("**=", "//=", ">>=", "<<=", "...")
_OPS2 = ("->", ":=", "**", "//", "<<", ">>", "<=", ">=", "==", "!=", "+=", "-=", "*=",
         "/=", "%=", "&=", "|=", "^=", "@=")
_OP1 = "+-*/%@&|^~<>="
_UNARY = frozenset(("-", "+", "~", "*", "**"))
# Bu turdeki tokenlardan sonra gelen - + ~ * ** tekli (unary) operatordur.
_UNARY_AFTER = frozenset(("open", "comma", "semi", "colon", "kw", "op", "other"))


def _ident_start(c: str) -> bool:
    return ("a" <= c <= "z") or ("A" <= c <= "Z") or c == "_" or c > "\x7f"


def _ident_part(c: str) -> bool:
    return _ident_start(c) or ("0" <= c <= "9")


def _is_digit(c: str) -> bool:
    return len(c) == 1 and "0" <= c <= "9"


def _scan_string(code: str, i: int, is_f: bool) -> int:
    """i acilis tirnagindadir; metin sabitinin bittigi konumu dondurur."""
    n = len(code)
    quote = code[i]
    triple = code[i + 1 : i + 3] == quote * 2
    i += 3 if triple else 1
    while i < n:
        c = code[i]
        if c == "\\":
            i += 2
            continue
        if triple:
            if code[i : i + 3] == quote * 3:
                return i + 3
        elif c == quote:
            return i + 1
        elif c == "\n":
            return i
        if is_f and c == "{":
            if code[i + 1 : i + 2] == "{":
                i += 2
                continue
            i = _scan_fexpr(code, i + 1, triple)
            continue
        i += 1
    return n


def _scan_fexpr(code: str, i: int, triple: bool) -> int:
    """f-string icindeki {ifade}; ic ice tirnaklar Python 3.12'deki gibi acilabilir."""
    n = len(code)
    depth = 1
    while i < n and depth > 0:
        c = code[i]
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
        elif c in "\"'":
            i = _scan_string(code, i, False)
            continue
        elif c == "\n" and not triple:
            return i
        i += 1
    return i


def _space_between(a: tuple[str, str] | None, b: tuple[str, str]) -> bool:
    """Ayni satirdaki iki token arasina bosluk konup konmayacagi; (tur, rol) ciftleri."""
    if a is None:
        return False
    ak, ar = a
    bk, br = b
    if bk in ("close", "comma", "semi", "colon"):
        return False
    if ak == "open" or (ak == "colon" and ar == "slice"):
        return False
    if ar in ("kwarg", "unary") or br == "kwarg":
        return False
    if ak == "op" or bk == "op":
        return True
    if ak == "dot" or bk == "dot":
        return ak == "kw" or bk == "kw" or (ak == "num" and bk == "dot")
    if bk == "open" and br == "call":
        return ak == "kw"
    return True


def canonical_spacing(code: str) -> str:
    """Satir ici bosluklari kanonik (PEP8'e yakin) bicime getirir.

    - ikili, atama ve karsilastirma operatorlerinin iki yanina birer bosluk,
    - virgul, noktali virgul ve (dilim disindaki) iki noktadan sonra bir bosluk,
    - parantez iclerinde, nokta cevresinde, cagri/indis parantezinden once bosluk yok,
    - anahtar kelime argumanlari ve varsayilanlar f(a=1) bitisik; tip ipuclu
      varsayilan def f(a: int = 1) bosluklu,
    - tekli -x, *args, **kw ve dekorator @ bitisik; dilimler a[1:-1] bitisik.
    Girinti, satir yapisi, metin sabitleri (f-string dahil) ve yorumlar korunur;
    satir sonu bosluklari silinir.
    """
    out: list[str] = []
    n = len(code)
    i = 0
    stack = [["", False, 0]]  # [parantez, tip ipucu goruldu, bekleyen lambda]
    state = {"prev": None, "line_prev": None, "stmt_start": True}

    def emit(kind: str, role: str, text: str) -> None:
        if _space_between(state["line_prev"], (kind, role)):
            out.append(" ")
        out.append(text)
        state["prev"] = kind
        state["line_prev"] = (kind, role)
        state["stmt_start"] = False

    line_start = True
    while i < n:
        c = code[i]
        if line_start:
            j = i
            while j < n and code[j] in " \t\f":
                j += 1
            out.append(code[i:j])
            i = j
            line_start = False
            continue
        if c in " \t\f":
            i += 1
        elif c == "\n":
            if out and out[-1].strip(" \t\f") == "":
                out.pop()
            out.append("\n")
            i += 1
            line_start = True
            state["line_prev"] = None
            if len(stack) == 1:
                state["prev"] = None
                state["stmt_start"] = True
        elif c == "\\" and code[i + 1 : i + 2] == "\n":
            out.append(" \\\n" if state["line_prev"] is not None else "\\\n")
            i += 2
            line_start = True
            state["line_prev"] = None
        elif c == "#":
            j = code.find("\n", i)
            j = n if j < 0 else j
            lead = "  " if state["line_prev"] is not None else ""
            out.append(lead + code[i:j].rstrip(" \t\f"))
            i = j
        elif c in "\"'":
            j = _scan_string(code, i, False)
            emit("str", "", code[i:j])
            i = j
        elif _ident_start(c):
            j = i
            while j < n and _ident_part(code[j]):
                j += 1
            word = code[i:j]
            low = word.lower()
            if j < n and code[j] in "\"'" and low in _STRING_PREFIXES:
                j = _scan_string(code, j, "f" in low)
                emit("str", "", code[i:j])
            elif word in _KEYWORDS:
                if word == "lambda":
                    stack[-1][2] += 1
                emit("kw", "", word)
            else:
                emit("name", "", word)
            i = j
        elif _is_digit(c) or (c == "." and _is_digit(code[i + 1 : i + 2])):
            j = i
            radix = code[i : i + 2].lower() in ("0x", "0o", "0b")
            while j < n and (_ident_part(code[j]) or code[j] == "."):
                j += 1
                if (not radix and code[j - 1] in "eE" and code[j : j + 1] in ("+", "-")
                        and _is_digit(code[j + 1 : j + 2])):
                    j += 1
            emit("num", "", code[i:j])
            i = j
        else:
            if code[i : i + 3] in _OPS3:
                tok = code[i : i + 3]
            elif code[i : i + 2] in _OPS2:
                tok = code[i : i + 2]
            else:
                tok = c
            i += len(tok)
            top = stack[-1]
            if tok == "...":
                emit("name", "", tok)
            elif tok in ("(", "[", "{"):
                emit("open", "call" if tok != "{" else "", tok)
                stack.append([tok, False, 0])
            elif tok in (")", "]", "}"):
                if len(stack) > 1:
                    stack.pop()
                emit("close", "", tok)
            elif tok == ",":
                top[1] = False
                emit("comma", "", tok)
            elif tok == ";":
                emit("semi", "", tok)
                if len(stack) == 1:
                    state["stmt_start"] = True
            elif tok == ":":
                role = ""
                if top[2] > 0:
                    top[2] -= 1
                elif top[0] == "[":
                    role = "slice"
                elif top[0] == "(":
                    top[1] = True
                emit("colon", role, tok)
            elif tok == ".":
                emit("dot", "", tok)
            elif tok == "=":
                kwarg = (top[0] == "(" and not top[1]) or top[2] > 0
                emit("op", "kwarg" if kwarg else "", tok)
            elif tok == "@" and state["stmt_start"]:
                emit("op", "unary", tok)
            elif tok in _UNARY and (state["prev"] is None or state["prev"] in _UNARY_AFTER):
                emit("op", "unary", tok)
            elif tok in _OPS3 or tok in _OPS2 or tok in _OP1:
                emit("op", "", tok)
            else:
                emit("other", "", tok)
    return "".join(out)
