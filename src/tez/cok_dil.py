"""Python disi diller (Java, JavaScript, C++) icin kod temizligi.

Python'daki normalize_code docstring/yorum siler ve AST ile dogrular. Suslu parantezli dillerde AST
yok; ayni amaca (modelin aciklama metnine degil kodun usluba bakmasi) yorum silme ile ulasilir:
- // ve /* */ yorumlari string ve karakter sabitlerinin disindaysa silinir (JS'de `...` sablon
  stringi ve /.../ duzenli ifade sabitleri de korunur),
- yalnizca yorumdan olusan satirlar tamamen atilir, satir sonu bosluklari kirpilir,
- sekmeler 4 bosluga acilir, ortak girinti kaldirilir, bastaki/sondaki bos satirlar atilir.
Gecerlilik icin parantezlerin ({[ dengeli olmasi istenir.

Bu modulun TypeScript karsiligi mobile/src/normalizeMulti.ts'dir; ikisi birebir ayni sonucu verir
(scripts/19_cok_dil_veri.py --fixture ile uretilen ornekler, mobile/test/normalizeMulti.ts).
"""
from __future__ import annotations

DILLER = ("python", "java", "javascript", "cpp")
DROID_DIL = {"Java": "java", "JavaScript": "javascript", "C++": "cpp"}

# JS'de '/' bu karakterlerden (ya da satir basindan) sonra gelirse bolme degil duzenli ifadedir.
_REGEX_ONCESI = set("(,=:[!&|?{};+-*%<>~^")
_REGEX_ONCESI_KELIME = {"return", "typeof", "case", "do", "else", "in", "of", "new", "delete", "void", "throw"}


def _onceki_kelime(kod: str, i: int) -> str:
    j = i
    while j > 0 and kod[j - 1] in " \t":
        j -= 1
    k = j
    while k > 0 and (kod[k - 1].isalnum() or kod[k - 1] in "_$"):
        k -= 1
    return kod[k:j]


def _onceki_karakter(kod: str, i: int) -> str:
    j = i - 1
    while j >= 0 and kod[j] in " \t\r\n":
        j -= 1
    return kod[j] if j >= 0 else ""


def _string_sonu(kod: str, i: int, tirnak: str) -> int:
    """kod[i] acilis tirnagi; kapanistan sonraki indeksi verir (satir sonunda biten bozuk string
    satir sonunda kapanmis sayilir; ` sablonlari satir atlayabilir)."""
    n = len(kod)
    j = i + 1
    while j < n:
        c = kod[j]
        if c == "\\":
            j += 2
            continue
        if c == tirnak:
            return j + 1
        if c == "\n" and tirnak != "`":
            return j
        j += 1
    return n


def _regex_sonu(kod: str, i: int) -> int:
    n = len(kod)
    j = i + 1
    sinif = False
    while j < n:
        c = kod[j]
        if c == "\\":
            j += 2
            continue
        if c == "\n":
            return j
        if sinif:
            if c == "]":
                sinif = False
        elif c == "[":
            sinif = True
        elif c == "/":
            j += 1
            while j < n and kod[j].isalpha():
                j += 1
            return j
        j += 1
    return n


def yorumlari_sil(kod: str, dil: str) -> str:
    """Yorumlari siler; yorumun yerine (satir yapisi korunsun diye) yalnizca satir sonlari kalir."""
    tirnaklar = "\"'`" if dil == "javascript" else "\"'"
    out: list[str] = []
    i, n = 0, len(kod)
    while i < n:
        c = kod[i]
        if c in tirnaklar:
            j = _string_sonu(kod, i, c)
            out.append(kod[i:j])
            i = j
        elif kod.startswith("//", i):
            j = kod.find("\n", i)
            i = n if j < 0 else j
        elif kod.startswith("/*", i):
            j = kod.find("*/", i + 2)
            j = n if j < 0 else j + 2
            out.append("\n" * kod.count("\n", i, j))
            i = j
        elif (c == "/" and dil == "javascript"
              and (_onceki_karakter(kod, i) in _REGEX_ONCESI or _onceki_karakter(kod, i) == ""
                   or _onceki_kelime(kod, i) in _REGEX_ONCESI_KELIME)):
            j = _regex_sonu(kod, i)
            out.append(kod[i:j])
            i = j
        else:
            out.append(c)
            i += 1
    return "".join(out)


def _dengeli(kod: str, dil: str) -> bool:
    """Yorumlari silinmis kodda ({[ parantezleri (string disinda) dengeli mi."""
    tirnaklar = "\"'`" if dil == "javascript" else "\"'"
    eslik = {")": "(", "]": "[", "}": "{"}
    yigin: list[str] = []
    i, n = 0, len(kod)
    while i < n:
        c = kod[i]
        if c in tirnaklar:
            i = _string_sonu(kod, i, c)
            continue
        if c in "([{":
            yigin.append(c)
        elif c in ")]}":
            if not yigin or yigin.pop() != eslik[c]:
                return False
        i += 1
    return not yigin


def normalize_c_benzeri(kod: str, dil: str) -> str | None:
    """Java/JavaScript/C++ kodunu temizler; gecersizse None."""
    if dil not in DILLER or dil == "python":
        raise ValueError(f"desteklenmeyen dil: {dil}")
    kod = kod.replace("\r\n", "\n").replace("\r", "\n")
    temiz = yorumlari_sil(kod, dil)
    satirlar = []
    for ham, yeni in zip(kod.split("\n"), temiz.split("\n")):
        yeni = yeni.expandtabs(4).rstrip()
        # Yalnizca yorumdan olusan satir (ham satirda yazi vardi, temizlenince bos kaldi) atilir.
        if not yeni and ham.strip():
            continue
        satirlar.append(yeni)
    while satirlar and not satirlar[0]:
        satirlar.pop(0)
    while satirlar and not satirlar[-1]:
        satirlar.pop()
    if not satirlar:
        return None
    girinti = min(len(s) - len(s.lstrip(" ")) for s in satirlar if s)
    satirlar = [s[girinti:] for s in satirlar]
    sonuc = "\n".join(satirlar) + "\n"
    if not _dengeli(sonuc, dil):
        return None
    return sonuc
