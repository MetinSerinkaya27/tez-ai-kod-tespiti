"""Telefona konacak FP16 UniXcoder modelinin dogrulugu ve hizi.

Model cihazda onnxruntime ile calisir; bu betik ayni dosyayi (model.fp16.onnx) ayni
kalibrasyon ve esikle test ve gercek dunya setlerinde olcer, tek basina tahmin
suresini telefon benzeri dort is parcacigiyla verir.
Cikti: outputs/onnx/sonuc.json
"""
from __future__ import annotations

import json
import time

import numpy as np
import onnxruntime as ort

from tez.codebert import CodeBertDetector, encode_codes, pad_batch
from tez.dataset import load_jsonl
from tez.metrics import compute_metrics
from tez.paths import DATA, MODELS, OUTPUTS, TEST_JSONL
from tez.real_world_eval import build_rows

MODEL_DIR = MODELS / "unixcoder"
ONNX_PATH = MODEL_DIR / "onnx" / "model.fp16.onnx"
BATCH = 8
LATENCY_N = 40
PHONE_THREADS = 4


def session(threads: int | None = None) -> ort.InferenceSession:
    opts = ort.SessionOptions()
    if threads:
        opts.intra_op_num_threads = threads
    return ort.InferenceSession(str(ONNX_PATH), opts, providers=["CPUExecutionProvider"])


def predict(sess, det: CodeBertDetector, codes: list[str], batch_size: int = BATCH) -> np.ndarray:
    """CodeBertDetector.predict_proba ile ayni kodlama ve kalibrasyon, ONNX cikisiyla."""
    seqs, _ = encode_codes(det.tokenizer, codes, det.max_length, det.trunc, det.head_frac)
    order = np.argsort([len(s) for s in seqs], kind="stable")
    out = np.empty(len(seqs), dtype=np.float32)
    for start in range(0, len(order), batch_size):
        idx = order[start : start + batch_size]
        batch = pad_batch([seqs[i] for i in idx], det.tokenizer.pad_token_id)
        feeds = {k: batch[k].numpy().astype(np.int64) for k in ("input_ids", "attention_mask")}
        logits = sess.run(["logits"], feeds)[0]
        d = logits[:, 1] - logits[:, 0]
        out[idx] = 1 / (1 + np.exp(-(d / det.temperature + det.bias)))
    return out


def tnr(m: dict) -> float:
    return m["tn"] / max(1, m["tn"] + m["fp"])


def main() -> None:
    det = CodeBertDetector.from_dir(MODEL_DIR, device="cpu")
    sess = session()
    test = load_jsonl(TEST_JSONL)
    real = build_rows(load_jsonl(DATA / "real_world" / "human.jsonl"),
                      load_jsonl(DATA / "real_world" / "ai.jsonl"))
    report = {"model_mb": round(ONNX_PATH.stat().st_size / 1e6, 1),
              "threshold": float(det.threshold), "sets": {}}
    for name, rows in (("test", test), ("gercek_dunya", real)):
        y = [r["label"] for r in rows]
        probs = predict(sess, det, [r["code"] for r in rows])
        m = compute_metrics(y, probs, det.threshold)
        m["insan_dogru"] = tnr(m)
        report["sets"][name] = m
        print(f"{name}: n={m['n']} AUC={m['roc_auc']:.4f} F1={m['f1']:.4f} "
              f"dogruluk={m['accuracy']:.4f} insan={m['insan_dogru']:.3f} AI={m['recall']:.3f}",
              flush=True)

    slow = session(PHONE_THREADS)
    sample = [r["code"] for r in test[:LATENCY_N]]
    times = []
    for code in sample:
        start = time.perf_counter()
        predict(slow, det, [code], 1)
        times.append(time.perf_counter() - start)
    report["tek_tahmin_sn"] = {"medyan": float(np.median(times)), "en_yuksek": float(max(times)),
                               "is_parcacigi": PHONE_THREADS}
    print(f"tek tahmin: medyan {np.median(times):.2f} sn, en yuksek {max(times):.2f} sn "
          f"({PHONE_THREADS} is parcacigi, bu bilgisayarin islemcisi)")

    out = OUTPUTS / "onnx" / "sonuc.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Yazildi -> {out}")


if __name__ == "__main__":
    main()
