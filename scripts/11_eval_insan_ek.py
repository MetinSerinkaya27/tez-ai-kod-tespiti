"""Egitimde hic gorulmemis insan kodunda yanlis AI alarmi olcumu.

Iki kaynak: Python standart kutuphanesi ve GitHub'daki sekiz projenin 2020 surumleri
(ChatGPT'den once; hicbiri CodeSearchNet depo listesinde yok). Yalnizca insan kodu
oldugu icin AUC degil, ai / insan / belirsiz dagilimi raporlanir.
Cikti: outputs/insan_ek/sonuc.json
"""
from __future__ import annotations

import ast
import json
import random
import sys
import sysconfig
import textwrap
import urllib.request
from collections import Counter
from pathlib import Path

from tez.ensemble import EnsembleDetector
from tez.normalize import normalize_code
from tez.paths import MODELS, ROOT

sys.path.insert(0, str(ROOT))
from app.demo import decide, device  # noqa: E402

CACHE = ROOT / "data" / "external" / "insan_ek"
OUT = ROOT / "outputs" / "insan_ek" / "sonuc.json"
MIN_LINES, MAX_LINES = 8, 50

STDLIB = ("textwrap", "shlex", "fractions", "calendar", "difflib", "configparser", "argparse",
          "csv", "ftplib", "glob", "gzip", "heapq", "imaplib", "mailbox", "netrc", "ntpath",
          "optparse", "pprint", "quopri", "smtplib", "statistics", "tarfile", "urllib/parse",
          "zipfile/__init__", "email/utils", "http/cookiejar", "json/encoder", "locale",
          "plistlib", "sched")
STDLIB_N, STDLIB_SEED = 40, 7

# dosya adi -> (depo, etiket, yol)
GITHUB = {
    "arrow": ("arrow-py/arrow", "0.17.0", "arrow/arrow.py"),
    "black": ("psf/black", "20.8b1", "src/black/__init__.py"),
    "boltons": ("mahmoud/boltons", "20.2.1", "boltons/strutils.py"),
    "isort": ("PyCQA/isort", "5.6.4", "isort/wrap_modes.py"),
    "more_itertools": ("more-itertools/more-itertools", "v8.6.0", "more_itertools/more.py"),
    "pip": ("pypa/pip", "20.3", "src/pip/_internal/utils/misc.py"),
    "poetry": ("python-poetry/poetry", "1.1.4", "poetry/utils/helpers.py"),
    "tqdm": ("tqdm/tqdm", "v4.50.0", "tqdm/utils.py"),
}
GITHUB_PER_FILE, GITHUB_SEED = 5, 11


def functions(path: Path, label: str) -> list[tuple[str, str]]:
    """Dosyadaki uygun uzunluktaki ASCII fonksiyonlari (ad, kod) olarak dondurur."""
    src = path.read_text(encoding="utf-8", errors="ignore")
    out = []
    for node in ast.walk(ast.parse(src)):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            code = ast.get_source_segment(src, node)
            if code and MIN_LINES <= len(code.splitlines()) <= MAX_LINES and code.isascii():
                out.append((f"{label}.{node.name}", textwrap.dedent(code)))
    return out


def stdlib_sample() -> list[tuple[str, str]]:
    lib = Path(sysconfig.get_paths()["stdlib"])
    funcs = []
    for mod in STDLIB:
        path = lib / f"{mod}.py"
        if path.exists():
            funcs += functions(path, mod)
    return random.Random(STDLIB_SEED).sample(funcs, STDLIB_N)


def github_sample() -> list[tuple[str, str]]:
    CACHE.mkdir(parents=True, exist_ok=True)
    rng = random.Random(GITHUB_SEED)
    pick = []
    for name, (repo, tag, path) in sorted(GITHUB.items()):
        local = CACHE / f"{name}.py"
        if not local.exists():
            url = f"https://raw.githubusercontent.com/{repo}/{tag}/{path}"
            urllib.request.urlretrieve(url, local)
        funcs = functions(local, name)
        pick += rng.sample(funcs, min(GITHUB_PER_FILE, len(funcs)))
    return pick


def main() -> None:
    det = EnsembleDetector.load(MODELS / "ensemble_final", device=device())
    report = {"threshold": float(det.threshold), "sets": {}}
    for set_name, sample in (("stdlib", stdlib_sample()), ("github_2020", github_sample())):
        kept = [(n, normalize_code(c)) for n, c in sample]
        kept = [(n, c) for n, c in kept if c is not None]
        probs = det.predict_proba([c for _, c in kept])
        rows = [{"ad": n, "ai_olasiligi": float(p), "karar": decide(float(p), det.threshold)}
                for (n, _), p in zip(kept, probs)]
        counts = Counter(r["karar"] for r in rows)
        report["sets"][set_name] = {"n": len(rows), "dagilim": dict(counts), "ornekler": rows}
        print(f"{set_name}: n={len(rows)} {dict(counts)}")
        for r in rows:
            if r["karar"] != "insan":
                print(f"  {r['karar']:9s} {r['ai_olasiligi']:.2f} {r['ad']}")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Yazildi -> {OUT}")


if __name__ == "__main__":
    main()
