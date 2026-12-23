"""Mobil uygulamanin cihazda kullanacagi model dosyalarini hazirlar.

mobile/assets/model/ altina nicemlenmis UniXcoder modelini, tokenizer verisini ve
kalibrasyon ayarlarini yazar. --fixture, TypeScript kod temizleme ve tokenizer
portunun Python ile birebir ayni olup olmadigini olcen veriyi uretir
(mobile/test/parity.ts okur).
Calistirma: uv run python scripts/14_mobil_model_hazirla.py [--fixture]
"""
from __future__ import annotations

import argparse
import ast
import json
import random
import shutil
import sys
import sysconfig
import textwrap
import tokenize
from pathlib import Path

from tez.codebert import CodeBertDetector, float16_onnx, encode_codes
from tez.dataset import load_jsonl
from tez.paths import DATA, MODELS, ROOT, SEED, TEST_JSONL
from tez.real_world_eval import build_rows

sys.path.insert(0, str(ROOT))
from app.demo import prepare_code, validate_code  # noqa: E402

MODEL_DIR = MODELS / "unixcoder"
OUT = ROOT / "mobile" / "assets" / "model"
FIXTURES = ROOT / "mobile" / "test" / "fixtures"
EXTRA_DIR = DATA / "external" / "insan_ek"
STDLIB_FUNCS = 3000
STDLIB_FILES = 300
SKIP_DIRS = {"test", "tests", "site-packages", "__pycache__", "lib2to3", "idle_test"}


def write_assets() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    src = MODEL_DIR / "onnx" / "model.fp16.onnx"
    if not src.exists():
        float16_onnx(MODEL_DIR / "onnx" / "model.onnx", src)
    dst = OUT / "model.onnx"
    if not dst.exists() or dst.stat().st_mtime < src.stat().st_mtime:
        shutil.copy2(src, dst)

    raw = json.loads((MODEL_DIR / "tokenizer.json").read_text(encoding="utf-8"))
    vocab = raw["model"]["vocab"]
    ids = sorted(vocab.values())
    if ids != list(range(len(ids))):
        sys.exit("Sozluk id'leri ardisik degil; bicim yeniden dusunulmeli.")
    tokens = sorted(vocab, key=vocab.get)
    merges = [" ".join(m) if isinstance(m, list) else m for m in raw["model"]["merges"]]
    (OUT / "tokenizer.json").write_text(
        json.dumps({"vocab": tokens, "merges": merges}, ensure_ascii=False, separators=(",", ":")),
        encoding="utf-8",
    )

    det = CodeBertDetector.from_dir(MODEL_DIR, device="cpu")
    tok = det.tokenizer
    config = {
        "maxLength": det.max_length,
        "trunc": det.trunc,
        "headFrac": det.head_frac,
        "threshold": float(det.threshold),
        "temperature": float(det.temperature),
        "calibBias": float(det.bias),
        "specialTokens": {
            "cls": tok.cls_token_id, "sep": tok.sep_token_id, "pad": tok.pad_token_id,
            "unk": tok.unk_token_id, "mask": tok.mask_token_id,
        },
    }
    (OUT / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    print(f"Model dosyalari yazildi -> {OUT}")


def stdlib_sources() -> list[tuple[str, str]]:
    lib = Path(sysconfig.get_paths()["stdlib"])
    out = []
    for path in sorted(lib.rglob("*.py")):
        if SKIP_DIRS & set(path.relative_to(lib).parts):
            continue
        try:
            with tokenize.open(path) as f:
                src = f.read()
            ast.parse(src)
        except (SyntaxError, UnicodeDecodeError, ValueError):
            continue
        out.append((path.relative_to(lib).as_posix(), src))
    return out


def functions_of(name: str, src: str) -> list[tuple[str, str]]:
    out = []
    for node in ast.walk(ast.parse(src)):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            code = ast.get_source_segment(src, node)
            if code:
                out.append((f"{name}:{node.name}", textwrap.dedent(code)))
    return out


def write_fixtures() -> None:
    det = CodeBertDetector.from_dir(MODEL_DIR, device="cpu")
    rng = random.Random(SEED)
    cases: list[tuple[str, str, str]] = []
    test = load_jsonl(TEST_JSONL)
    real = build_rows(load_jsonl(DATA / "real_world" / "human.jsonl"),
                      load_jsonl(DATA / "real_world" / "ai.jsonl"))
    cases += [("test", r.get("id", ""), r["code"]) for r in test]
    cases += [("gercek_dunya", r["uid"], r["code"]) for r in real]

    sources = stdlib_sources()
    funcs = [f for name, src in sources for f in functions_of(name, src)]
    cases += [("stdlib_fonksiyon", n, c) for n, c in rng.sample(funcs, STDLIB_FUNCS)]
    cases += [("stdlib_dosya", n, s) for n, s in rng.sample(sources, STDLIB_FILES)]
    for path in sorted(EXTRA_DIR.glob("*.py")):
        src = path.read_text(encoding="utf-8", errors="ignore")
        cases.append(("insan_ek_dosya", path.name, src))
        cases += [("insan_ek_fonksiyon", n, c) for n, c in functions_of(path.stem, src)]

    FIXTURES.mkdir(parents=True, exist_ok=True)
    skipped = 0
    with open(FIXTURES / "parity.jsonl", "w", encoding="utf-8") as f:
        for kind, name, code in cases:
            if not validate_code(code)[0]:
                skipped += 1
                continue
            prepared, notes = prepare_code(code)
            ids = encode_codes(det.tokenizer, [prepared], det.max_length, det.trunc,
                               det.head_frac)[0][0]
            f.write(json.dumps({"kind": kind, "name": name, "input": code, "code": prepared,
                                "notes": len(notes), "ids": ids}, ensure_ascii=False) + "\n")
    print(f"Fixture: {len(cases) - skipped} kayit ({skipped} gecersiz atlandi) -> {FIXTURES}")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--fixture", action="store_true", help="parity verisini de uret")
    args = p.parse_args()
    write_assets()
    if args.fixture:
        write_fixtures()


if __name__ == "__main__":
    main()
