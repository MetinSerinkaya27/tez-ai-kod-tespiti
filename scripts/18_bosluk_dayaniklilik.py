"""Bosluk (whitespace) dayanikliligi deneyi.

Fotograftan OCR ile okunan kodda virgul/operator cevresindeki bosluklar sik sik
kaybolur ya da fazladan eklenir. Bu betik:
  1. test kumesinden sabit tohumla OCR benzeri bosluk bozulmalari uretir
     (yalnizca silme, yalnizca ekleme, karisik); metin sabitlerine dokunmaz ve
     AST esdegerligini dogrular,
  2. modeli temiz ve bozulmus kodlarda olcer; istenirse once tez.normalize'daki
     kanonik bosluk donusumunu (canonical_spacing) uygular,
  3. kanonik donusumun degismezligini (kanon(bozuk) == kanon(temiz)) raporlar.
Cikti: outputs/bosluk/<ad>.json

Ornek:
  uv run python scripts/18_bosluk_dayaniklilik.py --model-dir models/unixcoder --name unixcoder
  uv run python scripts/18_bosluk_dayaniklilik.py --model-dir models/unixcoder --name unixcoder --kanon
"""
from __future__ import annotations

import argparse
import ast
import io
import json
import random
import tokenize
from pathlib import Path

import numpy as np

from tez.dataset import load_jsonl
from tez.metrics import compute_metrics
from tez.normalize import canonical_spacing, normalize_code
from tez.paths import DATA, MODELS, OUTPUTS, ROOT, SEED, TEST_JSONL
from tez.real_world_eval import build_rows

# Bosluk silinebilecek/eklenebilecek komsu operatorler.
DROP_OPS = {",", ":", "=", "==", "!=", "<", ">", "<=", ">=", "+", "-", "*", "/", "//", "%",
            "**", "+=", "-=", "*=", "/=", "->", "(", ")", "[", "]", "{", "}", "|", "&", "@"}
INS_OPS = {".", "(", ")", "[", "]", ",", ":", "=", "{", "}"}
VARIANTS = {
    "silme": (0.5, 0.0),
    "ekleme": (0.0, 0.15),
    "karisik": (0.3, 0.08),
}


def _dump(code: str) -> str:
    return ast.dump(ast.parse(code), include_attributes=False)


def perturb_spacing(code: str, rng: random.Random, p_drop: float, p_ins: float) -> str:
    """Ayni fiziksel satirdaki komsu tokenlar arasindaki boslugu rastgele siler/ekler.

    Metin sabitleri ve f-string'lerin ici korunur; girinti degismez. AST degisirse
    orijinal kod dondurulur.
    """
    try:
        toks = list(tokenize.generate_tokens(io.StringIO(code).readline))
    except (tokenize.TokenError, SyntaxError, IndentationError):
        return code
    lines = code.split("\n")
    edits: list[tuple[int, int, int, str]] = []  # (satir, bas, son, yeni)
    fdepth = 0
    prev = None
    for t in toks:
        if t.type == tokenize.FSTRING_START:
            fdepth += 1
        inside_f = fdepth > 0 and t.type != tokenize.FSTRING_START
        if t.type == tokenize.FSTRING_END:
            fdepth -= 1
        if t.type in (tokenize.NL, tokenize.NEWLINE, tokenize.INDENT, tokenize.DEDENT,
                      tokenize.COMMENT, tokenize.ENDMARKER):
            prev = None
            continue
        if inside_f:
            prev = None if t.type != tokenize.FSTRING_END else t
            continue
        if prev is not None and prev.end[0] == t.start[0]:
            row = t.start[0] - 1
            a, b = prev.end[1], t.start[1]
            gap = lines[row][a:b]
            ops = {prev.string if prev.type == tokenize.OP else None,
                   t.string if t.type == tokenize.OP else None}
            if gap and gap.strip() == "" and ops & DROP_OPS and rng.random() < p_drop:
                edits.append((row, a, b, ""))
            elif not gap and ops & INS_OPS and rng.random() < p_ins:
                edits.append((row, a, b, " "))
        prev = t
    if not edits:
        return code
    for row, a, b, new in sorted(edits, reverse=True):
        lines[row] = lines[row][:a] + new + lines[row][b:]
    out = "\n".join(lines)
    try:
        if _dump(out) != _dump(code):
            return code
    except SyntaxError:
        return code
    return out


def make_variants(codes: list[str]) -> dict[str, list[str]]:
    out = {"temiz": list(codes)}
    for name, (pd_, pi) in VARIANTS.items():
        rng = random.Random(f"{SEED}-{name}")
        res = []
        for c in codes:
            new = normalize_code(perturb_spacing(c, rng, pd_, pi))
            res.append(c if new is None else new)
        out[name] = res
    return out


def bosluk_ornegi() -> dict[str, str]:
    src = (DATA / "foto_test" / "fotograf_kodlari.py").read_text(encoding="utf-8")
    kod1 = src.split("# ---- KOD 2")[0].split("\n", 1)[1]
    return {"orijinal": kod1,
            "virgul_bosluk_yok": kod1.replace("new_key, separator))", "new_key,separator))")}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model-dir", type=Path, default=MODELS / "unixcoder")
    ap.add_argument("--name", default="unixcoder")
    ap.add_argument("--kanon", action="store_true", help="tahminden once canonical_spacing uygula")
    ap.add_argument("--onnx", type=Path, default=None, help="PyTorch yerine bu ONNX dosyasi")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--no-real", action="store_true", help="gercek dunya setini atla")
    args = ap.parse_args()

    from tez.codebert import CodeBertDetector
    det = CodeBertDetector.from_dir(args.model_dir, device="cpu" if args.onnx else args.device)
    if args.onnx:
        import importlib.util
        spec = importlib.util.spec_from_file_location("e13", ROOT / "scripts" / "13_eval_onnx.py")
        e13 = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(e13)
        import onnxruntime as ort
        sess = ort.InferenceSession(str(args.onnx), providers=["CPUExecutionProvider"])

        def predict(codes):
            return e13.predict(sess, det, codes)
    else:
        def predict(codes):
            return np.asarray(det.predict_proba(codes, 16))

    prep = canonical_spacing if args.kanon else (lambda c: c)
    thr = float(det.threshold)
    report = {"model_dir": str(args.model_dir), "kanon": args.kanon, "threshold": thr,
              "onnx": str(args.onnx) if args.onnx else None, "sets": {}}

    test = load_jsonl(TEST_JSONL)
    y = np.array([r["label"] for r in test])
    variants = make_variants([r["code"] for r in test])
    p_clean = None
    for name, codes in variants.items():
        changed = sum(a != b for a, b in zip(codes, variants["temiz"]))
        inputs = [prep(c) for c in codes]
        p = predict(inputs)
        m = compute_metrics(y, p, thr)
        row = {"roc_auc": m["roc_auc"], "accuracy": m["accuracy"], "f1": m["f1"],
               "n": m["n"], "degisen": changed}
        if p_clean is None:
            p_clean = p
        else:
            row["ort_abs_dp"] = float(np.mean(np.abs(p - p_clean)))
            row["karar_degisen"] = int(np.sum((p >= thr) != (p_clean >= thr)))
            if args.kanon:
                row["kanon_esit"] = int(sum(a == b for a, b in zip(
                    inputs, [prep(c) for c in variants["temiz"]])))
        report["sets"][f"test_{name}"] = row
        print(f"test/{name:8s} AUC={row['roc_auc']:.4f} dogruluk={row['accuracy']:.4f} "
              f"degisen={changed} " + " ".join(f"{k}={v}" for k, v in row.items()
                                               if k in ("ort_abs_dp", "karar_degisen", "kanon_esit")),
              flush=True)

    if not args.no_real:
        real = build_rows(load_jsonl(DATA / "real_world" / "human.jsonl"),
                          load_jsonl(DATA / "real_world" / "ai.jsonl"))
        yr = np.array([r["label"] for r in real])
        codes = [r["code"] for r in real]  # 08 ve 13 ile ayni girdi
        p = predict([prep(c) for c in codes])
        m = compute_metrics(yr, p, thr)
        report["sets"]["gercek_dunya"] = {"roc_auc": m["roc_auc"], "accuracy": m["accuracy"],
                                          "f1": m["f1"], "n": m["n"]}
        print(f"gercek_dunya AUC={m['roc_auc']:.4f} dogruluk={m['accuracy']:.4f} n={m['n']}")

    ex = bosluk_ornegi()
    probs = predict([prep(normalize_code(v)) for v in ex.values()])
    report["ornek"] = {k: float(v) for k, v in zip(ex, probs)}
    for k, v in report["ornek"].items():
        print(f"ornek/{k:20s} AI olasiligi {v:.3f}")

    out = OUTPUTS / "bosluk" / f"{args.name}{'_kanon' if args.kanon else ''}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Yazildi -> {out}")


if __name__ == "__main__":
    main()
