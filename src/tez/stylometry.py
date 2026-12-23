"""Mobil uygulamadaki "Stil profili" icin sozcuksel stilometri ozellikleri.

`features.py` AST'ye dayanir; telefonda Python AST'si olmadigi icin burada
yalnizca satir ve basit bir sozcuk tarayicisiyla hesaplanabilen, yorumlanmasi
kolay ozellikler vardir. Ayni algoritma `mobile/src/stylometry.ts` icinde
birebir tekrarlanir; iki tarafin esitligi fixture ile test edilir.

Girdi normalize edilmis koddur (`normalize_code` / mobilde `prepareCode`):
egitim verisinde docstring ve yorumlar silinmis oldugu icin referans
dagilimlari da bu bicimde hesaplanir.

Esitlik kurallari (TS ile ayni olmasi icin):
- Uzunluklar Unicode kod noktasi sayisidir.
- Bosluk karakterleri yalnizca ' ', '\\t', '\\f', '\\v'.
- Tanimlayici karakterleri ASCII harf/rakam/'_' ile 127 ustu kod noktalari.

Ozellik secimi (train AUC, scripts/17_stil_referans.py): ~30 aday denendi.
AUC'si 0.5'e cok yakin olanlar (snake_case, tirnak tercihi, virgul boslugu,
try, ortalama satir uzunlugu...) ve yonu alt kumeler arasinda tersine donenler
(bos satir payi, tek harfli ad payi: DroidCollection'da AI tarafinda,
deepseek ciftlerinde ve val'de insan tarafinda) alinmadi. "self" kullanimi
CodeSearchNet metot kesiminden gelen bir kaynak izi oldugu icin alinmadi.
"""
from __future__ import annotations

# Python 3.12 anahtar kelimeleri + yumusak anahtar kelimeler; TS ile ayni sabit liste.
_KEYWORDS = {
    "False", "None", "True", "and", "as", "assert", "async", "await", "break",
    "class", "continue", "def", "del", "elif", "else", "except", "finally", "for",
    "from", "global", "if", "import", "in", "is", "lambda", "nonlocal", "not", "or",
    "pass", "raise", "return", "try", "while", "with", "yield",
    "match", "case", "type", "_",
}
_WS = " \t\f\v"
_STR_PREFIXES = {"r", "u", "b", "f", "br", "rb", "fr", "rf"}
_OPS3 = {"**=", "//=", ">>=", "<<=", "..."}
_OPS2 = {
    "->", "==", "!=", "<=", ">=", "**", "//", "<<", ">>", ":=", "+=", "-=",
    "*=", "/=", "%=", "&=", "|=", "^=", "@=",
}

# Uygulamada gosterilen ozellikler (sira korunur).
STYLE_FEATURES: list[str] = [
    "satir_sayisi",
    "satir_uzunlugu_max",
    "girinti_derinligi_max",
    "ad_uzunlugu_ort",
    "ad_cesitliligi",
    "tip_ipucu_var",
    "fstring_var",
    "eski_bicimlendirme_var",
    "is_none_var",
]


def _is_ident_start(c: str) -> bool:
    return c == "_" or ("a" <= c <= "z") or ("A" <= c <= "Z") or ord(c) > 127


def _is_ident_part(c: str) -> bool:
    return _is_ident_start(c) or ("0" <= c <= "9")


def _is_digit(c: str) -> bool:
    return "0" <= c <= "9"


def _lstrip_ws(s: str) -> str:
    i = 0
    while i < len(s) and s[i] in _WS:
        i += 1
    return s[i:]


def _rstrip_ws(s: str) -> str:
    j = len(s)
    while j > 0 and s[j - 1] in _WS:
        j -= 1
    return s[:j]


def lex(code: str) -> list[dict]:
    """Basit Python sozcuk tarayicisi.

    Her token: kind (name/str/num/op/comment), text, line (0 tabanli),
    start/end (kod noktasi indeksi), depth (token basinda parantez derinligi),
    quote (str icin: tirnak karakteri, triple: uclu tirnak mi), prefix.
    """
    toks: list[dict] = []
    n = len(code)
    i = 0
    line = 0
    depth = 0
    while i < n:
        c = code[i]
        if c == "\n":
            line += 1
            i += 1
            continue
        if c in _WS or c == "\r":
            i += 1
            continue
        if c == "\\" and i + 1 < n and code[i + 1] == "\n":
            # Ters bolu ile satir devami: sonraki satir mantiksal satir basi degil.
            toks.append({"kind": "cont", "text": "\\", "line": line,
                         "start": i, "end": i + 1, "depth": depth})
            i += 2
            line += 1
            continue
        if c == "#":
            j = i
            while j < n and code[j] != "\n":
                j += 1
            toks.append({"kind": "comment", "text": code[i:j], "line": line,
                         "start": i, "end": j, "depth": depth})
            i = j
            continue
        prefix = ""
        start = i
        if _is_ident_start(c):
            j = i
            while j < n and _is_ident_part(code[j]):
                j += 1
            word = code[i:j]
            if j < n and code[j] in "'\"" and word.lower() in _STR_PREFIXES:
                prefix = word.lower()
                i = j
                c = code[i]
            else:
                toks.append({"kind": "name", "text": word, "line": line,
                             "start": i, "end": j, "depth": depth})
                i = j
                continue
        if c in "'\"":
            triple = code[i:i + 3] == c * 3
            j = i + (3 if triple else 1)
            start_line = line
            closed = False
            while j < n:
                d = code[j]
                if d == "\\":
                    if j + 1 < n and code[j + 1] == "\n":
                        line += 1
                    j += 2
                    continue
                if triple:
                    if code[j:j + 3] == c * 3:
                        j += 3
                        closed = True
                        break
                    if d == "\n":
                        line += 1
                    j += 1
                else:
                    if d == c:
                        j += 1
                        closed = True
                        break
                    if d == "\n":
                        break
                    j += 1
            if j > n:
                j = n
            toks.append({"kind": "str", "text": code[start:j], "line": start_line,
                         "start": start, "end": j, "depth": depth, "quote": c,
                         "triple": triple, "prefix": prefix, "closed": closed})
            i = j
            continue
        if _is_digit(c) or (c == "." and i + 1 < n and _is_digit(code[i + 1])):
            j = i
            while j < n and (_is_ident_part(code[j]) or code[j] == "."):
                j += 1
            toks.append({"kind": "num", "text": code[i:j], "line": line,
                         "start": i, "end": j, "depth": depth})
            i = j
            continue
        if code[i:i + 3] in _OPS3:
            op = code[i:i + 3]
        elif code[i:i + 2] in _OPS2:
            op = code[i:i + 2]
        else:
            op = c
        toks.append({"kind": "op", "text": op, "line": line,
                     "start": i, "end": i + len(op), "depth": depth})
        if op in ("(", "[", "{"):
            depth += 1
        elif op in (")", "]", "}"):
            depth = max(0, depth - 1)
        i += len(op)
    return toks


def _lines(code: str) -> list[str]:
    lines = code.split("\n")
    while lines and _lstrip_ws(lines[-1]) == "":
        lines.pop()
    return lines


def _indent_width(line: str) -> int:
    w = 0
    for c in line:
        if c == " ":
            w += 1
        elif c == "\t":
            w = (w // 8 + 1) * 8
        elif c in "\f\v":
            continue
        else:
            break
    return w


def _max_nesting(lines: list[str], toks: list[dict]) -> int:
    """Mantiksal satir baslarinin girinti yiginindan en derin seviye."""
    first_tok: dict[int, dict] = {}
    covered: set[int] = set()
    for t in toks:
        if t["kind"] == "cont":
            covered.add(t["line"] + 1)
            continue
        if t["line"] not in first_tok:
            first_tok[t["line"]] = t
        if t["kind"] == "str" and t["triple"]:
            # Cok satirli dizgenin ic satirlari mantiksal satir basi degildir.
            extra = t["text"].count("\n")
            covered.update(range(t["line"] + 1, t["line"] + extra + 1))
    stack = [0]
    best = 0
    for idx, line in enumerate(lines):
        t = first_tok.get(idx)
        if t is None or idx in covered or t["depth"] > 0 or t["kind"] == "comment":
            continue
        w = _indent_width(line)
        if w > stack[-1]:
            stack.append(w)
        else:
            while len(stack) > 1 and w < stack[-1]:
                stack.pop()
            if w > stack[-1]:
                stack.append(w)
        best = max(best, len(stack) - 1)
    return best


def _has_type_hints(toks: list[dict]) -> bool:
    """Ilk def imzasinda parametre tipi (ust duzey ':') ya da donus tipi ('->') var mi."""
    k = 0
    while k < len(toks) and not (toks[k]["kind"] == "name" and toks[k]["text"] == "def"):
        k += 1
    if k + 2 >= len(toks) or toks[k + 2]["text"] != "(":
        return False
    level = 0
    for j in range(k + 2, len(toks)):
        t = toks[j]
        if t["kind"] != "op":
            continue
        if t["text"] in ("(", "[", "{"):
            level += 1
        elif t["text"] in (")", "]", "}"):
            level -= 1
            if level == 0:
                return j + 1 < len(toks) and toks[j + 1]["text"] == "->"
        elif level == 1 and t["text"] == ":":
            return True
    return False


def _div(a: float, b: float) -> float:
    return a / b if b else 0.0


def style_features(code: str) -> dict[str, float]:
    """Normalize edilmis koddan STYLE_FEATURES sirasiyla ozellik sozlugu."""
    code = code.replace("\r\n", "\n").replace("\r", "\n")
    lines = _lines(code)
    toks = lex(code)
    nonblank = [ln for ln in lines if _lstrip_ws(ln) != ""]
    full = [len(_rstrip_ws(ln)) for ln in nonblank]

    all_names = [t["text"] for t in toks if t["kind"] == "name"]
    names = [x for x in all_names if x not in _KEYWORDS]
    uniq = sorted(set(names))

    fstring = False
    old_fmt = False
    is_none = False
    for k, t in enumerate(toks):
        prev = toks[k - 1] if k > 0 else None
        nxt = toks[k + 1] if k + 1 < len(toks) else None
        if t["kind"] == "str" and "f" in t["prefix"]:
            fstring = True
        # "..." % x  ya da  "...".format(...)
        if t["kind"] == "op" and t["text"] == "%" and prev is not None and prev["kind"] == "str":
            old_fmt = True
        if (t["kind"] == "name" and t["text"] == "format" and prev is not None
                and prev["text"] == "." and nxt is not None and nxt["text"] == "("):
            old_fmt = True
        if t["kind"] == "name" and t["text"] == "is" and nxt is not None:
            after = nxt
            if nxt["kind"] == "name" and nxt["text"] == "not" and k + 2 < len(toks):
                after = toks[k + 2]
            if after["kind"] == "name" and after["text"] == "None":
                is_none = True

    return {
        "satir_sayisi": float(len(nonblank)),
        "satir_uzunlugu_max": float(max(full)) if full else 0.0,
        "girinti_derinligi_max": float(_max_nesting(lines, toks)),
        "ad_uzunlugu_ort": _div(sum(len(u) for u in uniq), len(uniq)),
        "ad_cesitliligi": _div(len(uniq), len(names)),
        "tip_ipucu_var": 1.0 if _has_type_hints(toks) else 0.0,
        "fstring_var": 1.0 if fstring else 0.0,
        "eski_bicimlendirme_var": 1.0 if old_fmt else 0.0,
        "is_none_var": 1.0 if is_none else 0.0,
    }


# Arayuzde gosterilen ad ve bicim: sayi (tam/ondalik), oran (yuzde), ikili (var/yok).
STYLE_LABELS: dict[str, tuple[str, str]] = {
    "satir_sayisi": ("Kod uzunluğu (dolu satır)", "sayi"),
    "satir_uzunlugu_max": ("En uzun satır (karakter)", "sayi"),
    "girinti_derinligi_max": ("En derin girinti seviyesi", "sayi"),
    "ad_uzunlugu_ort": ("Ortalama ad uzunluğu (karakter)", "ondalik"),
    "ad_cesitliligi": ("Ad çeşitliliği (farklı / toplam ad)", "oran"),
    "tip_ipucu_var": ("Tip belirtme (a: int, -> str)", "ikili"),
    "fstring_var": ("f-string kullanımı", "ikili"),
    "eski_bicimlendirme_var": ("Eski biçimlendirme (% veya .format)", "ikili"),
    "is_none_var": ("is None kontrolü", "ikili"),
}

# Kutudaki AI payi bu esiklerin disindaysa ozellik o tarafa "yakin" sayilir.
LEAN_LOW = 0.42
LEAN_HIGH = 0.58


def bin_index(cuts: list[float], value: float) -> int:
    """Kesim noktalarina gore kutu numarasi: value >= c olan kesimlerin sayisi."""
    return sum(1 for c in cuts if value >= c)


def lean(ai_share: float) -> str:
    """Kutudaki AI payindan yon: 'insan', 'ai' ya da 'notr'."""
    if ai_share >= LEAN_HIGH:
        return "ai"
    if ai_share <= LEAN_LOW:
        return "insan"
    return "notr"
