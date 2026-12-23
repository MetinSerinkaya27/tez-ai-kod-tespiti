"""Koda ozel satir OCR modeli: sentetik kod satiri goruntuleriyle sifirdan egitilen CRNN.

Genel amacli OCR (ML Kit, PaddleOCR) gercek telefon fotograflarinda kod sembollerini
(= { } _ ") kaciriyordu. Bu model yalnizca 95 yazdirilabilir ASCII karakteri tanir; egitim
verisi egitim bolmesindeki gercek Python satirlarindan her adimda yeniden cizilir (font,
tema, renk, egiklik, bulaniklik, JPEG sikistirma, parlama). Girdi ve cikis bicimi telefondaki
PaddleOCR ile aynidir (BGR, yukseklik 48, (x/255-0.5)/0.5; cikis [1, adim, sinif]).

Gercek test: data/ocr_gercek/ altindaki telefon fotografi satirlari; egitimde kullanilmaz.
Cikti: models/ocr/kod_ocr.pt, models/ocr/kod_ocr.onnx, models/ocr/keys.json
Calistirma: uv run python scripts/16_ocr_egit.py [--adim 20000]
"""
from __future__ import annotations

import argparse
import colorsys
import io
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from tez.dataset import load_jsonl
from tez.paths import DATA, MODELS, SEED, TRAIN_JSONL

OUT = MODELS / "ocr"
REAL = DATA / "ocr_gercek"
HEIGHT = 48
MAX_WIDTH = 1600
KEYS = [chr(c) for c in range(33, 127)] + [" "]
INDEX = {ch: i + 1 for i, ch in enumerate(KEYS)}
# Windows fontlari + ucretsiz kodlama fontlari (OFL; models/ocr/fontlar). Ilk denemede yalnizca
# Windows fontlari vardi; telefon fotografindaki Cascadia benzeri "l" harfini "1"/"k" okuyordu.
SYSTEM_FONTS = ["consola.ttf", "consolab.ttf", "cour.ttf", "courbd.ttf", "lucon.ttf", "72-Monospace-Rg.ttf"]
FONT_DIR = Path("C:/Windows/Fonts")
EXTRA_FONT_DIR = MODELS / "ocr" / "fontlar"
FONTS = [str(FONT_DIR / f) for f in SYSTEM_FONTS] + sorted(str(f) for f in EXTRA_FONT_DIR.glob("*.ttf"))
MAX_CHARS = 110


def code_lines() -> list[str]:
    """Egitim bolmesindeki kodlarin satirlari (bas bosluklar atilir; girintiyi duzen kurar)."""
    lines = set()
    for rec in load_jsonl(TRAIN_JSONL):
        for line in rec["code"].splitlines():
            line = line.strip()
            if 2 <= len(line) and all(ch in INDEX for ch in line):
                lines.add(line[:MAX_CHARS])
    return sorted(lines)


# Gercek test satirlarindan hicbiri burada yok (test setinde "# ---- KOD 1 ----" var).
COMMENTS = ["# TODO: fix this", "# ---- part two ----", "# Example usage", "# check the input", "# noqa",
            "# ==== helpers ====", "# -*- coding: utf-8 -*-"]
SHORT_EXTRA = ["else:", "try:", "pass", "break", "continue", "finally:", "return", "return None",
               "return True", "return False", "return result", "raise", "}", ")", "])", "yield x"]
# Editor temalarinin sozdizimi renkleri (VS Code Dark+/Light+, Monokai); koyu ve acik.
DARK_THEMES = [
    ((30, 30, 30), [(197, 134, 192), (86, 156, 214), (220, 220, 170), (206, 145, 120), (156, 220, 254),
                    (212, 212, 212), (181, 206, 168), (78, 201, 176)]),
    ((39, 40, 34), [(249, 38, 114), (166, 226, 46), (230, 219, 116), (253, 151, 31), (102, 217, 239),
                    (248, 248, 242), (174, 129, 255)]),
    ((40, 44, 52), [(198, 120, 221), (97, 175, 239), (229, 192, 123), (152, 195, 121), (224, 108, 117),
                    (171, 178, 191), (86, 182, 194)]),
]
LIGHT_THEMES = [
    ((255, 255, 255), [(175, 0, 219), (0, 0, 255), (121, 94, 38), (163, 21, 21), (0, 16, 128),
                       (0, 0, 0), (9, 134, 88), (38, 127, 153)]),
    ((250, 250, 250), [(166, 38, 164), (64, 120, 242), (193, 132, 1), (80, 161, 79), (228, 86, 73),
                       (56, 58, 66)]),
]


class Renderer:
    """Bir satiri ekran fotografina benzer bicimde cizer ve bozar."""

    def __init__(self, rng: random.Random):
        self.rng = rng
        self.fonts = {}

    def font(self, name: str, size: int) -> ImageFont.FreeTypeFont:
        key = (name, size)
        if key not in self.fonts:
            self.fonts[key] = ImageFont.truetype(name, size)
        return self.fonts[key]

    def colors(self):
        r = self.rng
        dark = r.random() < 0.65
        if r.random() < 0.7:  # gercek editor temasi, biraz oynatilmis
            bg, palette = r.choice(DARK_THEMES if dark else LIGHT_THEMES)
            jitter = lambda c: tuple(max(0, min(255, v + r.randint(-20, 20))) for v in c)
            return jitter(bg), [jitter(c) for c in palette]
        # Rastgele doygun renkler (pembe/mor gibi bir kanali dusuk renkler dahil)
        bg = tuple(r.randint(10, 60) for _ in range(3)) if dark else tuple(r.randint(215, 255) for _ in range(3))
        palette = []
        for _ in range(5):
            hue = colorsys.hsv_to_rgb(r.random(), r.uniform(0.2, 0.9), r.uniform(0.75, 1.0) if dark else r.uniform(0.25, 0.6))
            palette.append(tuple(int(v * 255) for v in hue))
        return bg, palette

    def render(self, text: str) -> np.ndarray:
        r = self.rng
        size = r.randint(18, 44)
        font = self.font(r.choice(FONTS), size)
        bg, palette = self.colors()
        ascent, descent = font.getmetrics()
        width = int(font.getlength(text)) + 4
        pad_x = int(size * r.uniform(0.6, 1.6))
        img = Image.new("RGB", (width + 2 * pad_x, ascent + descent + size), bg)
        draw = ImageDraw.Draw(img)
        x, y = pad_x, size // 2
        # Girinti kilavuz cizgileri: kirpintinin sol payina dusen ince dikey cizgiler (etikette yok).
        if r.random() < 0.5:
            guide = tuple(max(0, min(255, c + (45 if sum(bg) < 384 else -45))) for c in bg)
            for gx in range(int(r.uniform(0.1, 0.6) * pad_x), pad_x - 2, max(6, int(font.getlength("    ")))):
                draw.line([(gx, 0), (gx, img.height)], fill=guide, width=r.choice([1, 1, 2]))
        # Sozdizimi renklendirmesine benzesin: her kelime/isaret grubu rastgele paletten.
        for token in _tokens(text):
            draw.text((x, y), token, font=font, fill=r.choice(palette))
            x += font.getlength(token)
        # ML Kit kutusu harfe sikidir: dikeyde metnin hemen etrafindan kesilir.
        top = max(0, y - int(size * r.uniform(0.0, 0.25)))
        bottom = min(img.height, y + ascent + descent - int(size * r.uniform(0.0, 0.15)) + 2)
        img = img.crop((0, top, img.width, bottom))
        return self.degrade(img)

    def degrade(self, img: Image.Image) -> np.ndarray:
        r = self.rng
        w, h = img.size
        # Hafif perspektif / egiklik
        if r.random() < 0.7:
            dx, dy = w * r.uniform(-0.02, 0.02), h * r.uniform(-0.15, 0.15)
            coeffs = _perspective([(0, 0), (w, 0), (w, h), (0, h)],
                                  [(dx, dy), (w + dx, -dy), (w - dx, h + dy), (-dx, h - dy)])
            img = img.transform((w, h), Image.PERSPECTIVE, coeffs, Image.BILINEAR)
        # Kucultup buyutme: uzaktan cekilmis fotograf
        if r.random() < 0.8:
            scale = r.uniform(0.35, 0.9)
            img = img.resize((max(8, int(w * scale)), max(8, int(h * scale))), Image.BILINEAR)
            img = img.resize((w, h), Image.BICUBIC)
        if r.random() < 0.5:
            img = img.filter(ImageFilter.GaussianBlur(r.uniform(0.3, 1.4)))
        arr = np.asarray(img).astype(np.float32)
        # Parlama: yatay/dikey yumusak isik gradyani
        if r.random() < 0.5:
            grad = np.linspace(r.uniform(-40, 10), r.uniform(-10, 50), arr.shape[1])[None, :, None]
            arr = arr + grad
        # Ekran deseni (moire): ince sinus cizgileri
        if r.random() < 0.3:
            yy, xx = np.mgrid[0:arr.shape[0], 0:arr.shape[1]]
            period, angle = r.uniform(2.5, 7), r.uniform(0, math.pi)
            arr = arr + r.uniform(3, 12) * np.sin((xx * math.cos(angle) + yy * math.sin(angle)) * 2 * math.pi / period)[..., None]
        arr = arr * r.uniform(0.75, 1.25) + r.uniform(-25, 25)
        arr = arr + np.random.normal(0, r.uniform(0, 9), arr.shape)
        img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
        # WhatsApp benzeri JPEG sikistirma
        if r.random() < 0.85:
            buf = io.BytesIO()
            img.save(buf, "JPEG", quality=r.randint(25, 92))
            img = Image.open(buf).convert("RGB")
        return np.asarray(img)


def _tokens(text: str) -> list[str]:
    out, cur = [], ""
    for ch in text:
        if cur and (ch.isalnum() or ch == "_") != (cur[-1].isalnum() or cur[-1] == "_"):
            out.append(cur)
            cur = ""
        cur += ch
    return out + ([cur] if cur else [])


def _perspective(src, dst):
    a = []
    for (x, y), (u, v) in zip(dst, src):
        a.append([x, y, 1, 0, 0, 0, -u * x, -u * y])
        a.append([0, 0, 0, x, y, 1, -v * x, -v * y])
    b = np.array(src).reshape(8)
    return np.linalg.solve(np.array(a, dtype=np.float64), b).tolist()


def to_tensor(rgb: np.ndarray) -> torch.Tensor:
    """Telefondakiyle ayni on isleme: yukseklik 48, BGR, (x/255-0.5)/0.5."""
    h, w = rgb.shape[:2]
    new_w = max(HEIGHT, min(MAX_WIDTH, math.ceil(HEIGHT * w / h)))
    img = Image.fromarray(rgb).resize((new_w, HEIGHT), Image.BILINEAR)
    arr = np.asarray(img).astype(np.float32)[:, :, ::-1]
    arr = (arr / 255 - 0.5) / 0.5
    return torch.from_numpy(arr.transpose(2, 0, 1).copy())


class Synthetic(torch.utils.data.IterableDataset):
    def __init__(self, lines: list[str], seed: int):
        self.lines, self.seed = lines, seed
        # Kisa satirlar (else:, return x) gercek testte en cok bozulanlardi; ayrica orneklenir.
        self.short = [l for l in lines if len(l) <= 14] + SHORT_EXTRA

    def __iter__(self):
        info = torch.utils.data.get_worker_info()
        rng = random.Random(self.seed + (info.id if info else 0) + int(time.time()))
        np.random.seed(rng.randint(0, 2**31))
        renderer = Renderer(rng)
        while True:
            roll = rng.random()
            text = rng.choice(COMMENTS) if roll < 0.03 else rng.choice(self.short) if roll < 0.2 else rng.choice(self.lines)
            yield to_tensor(renderer.render(text)), text


def collate(batch):
    width = max(x.shape[2] for x, _ in batch)
    images = torch.full((len(batch), 3, HEIGHT, width), 0.0)
    for i, (x, _) in enumerate(batch):
        images[i, :, :, : x.shape[2]] = x
        # Sag dolguyu satirin son sutunuyla doldur (siyah serit yanlis karakter dogurmasin).
        images[i, :, :, x.shape[2]:] = x[:, :, -1:]
    texts = [t for _, t in batch]
    targets = torch.tensor([INDEX[ch] for t in texts for ch in t], dtype=torch.long)
    lengths = torch.tensor([len(t) for t in texts], dtype=torch.long)
    return images, targets, lengths, texts


class CRNN(nn.Module):
    """VGG benzeri CNN (yukseklik 48 -> 1, genislik /8; PaddleOCR ile ayni oran) + BiLSTM + CTC."""

    def __init__(self, classes: int = len(KEYS) + 1):
        super().__init__()

        def block(cin, cout, pool):
            layers = [nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True)]
            return layers + ([nn.MaxPool2d(pool)] if pool else [])

        self.cnn = nn.Sequential(
            *block(3, 32, (2, 2)),        # 24 x W/2
            *block(32, 64, (2, 2)),       # 12 x W/4
            *block(64, 128, None),
            *block(128, 128, (2, 2)),     # 6 x W/8
            *block(128, 256, None),
            *block(256, 256, (2, 1)),     # 3 x W/8
            nn.Conv2d(256, 256, (3, 1), bias=False), nn.BatchNorm2d(256), nn.ReLU(inplace=True),  # 1 x W/8
        )
        self.rnn = nn.LSTM(256, 192, num_layers=2, bidirectional=True, batch_first=True, dropout=0.1)
        self.head = nn.Linear(384, classes)

    def forward(self, x):
        f = self.cnn(x).squeeze(2).permute(0, 2, 1)  # [B, T, C]
        f, _ = self.rnn(f)
        return self.head(f)  # [B, T, sinif] logit; telefonda argmax yeterli


def greedy(logits: torch.Tensor) -> list[str]:
    out = []
    for ids in logits.argmax(-1).tolist():
        text, prev = "", 0
        for i in ids:
            if i and i != prev:
                text += KEYS[i - 1]
            prev = i
        out.append(text)
    return out


def cer(ref: str, hyp: str) -> float:
    prev = list(range(len(hyp) + 1))
    for i, a in enumerate(ref, 1):
        cur = [i]
        for j, b in enumerate(hyp, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (a != b)))
        prev = cur
    return prev[-1] / max(1, len(ref))


def real_set() -> list[tuple[torch.Tensor, str]]:
    """Telefon fotograflarindan kirpilmis satirlar (labels.json: dosya -> dogru metin)."""
    labels = REAL / "labels.json"
    if not labels.exists():
        return []
    items = json.loads(labels.read_text(encoding="utf-8"))
    return [(to_tensor(np.asarray(Image.open(REAL / name).convert("RGB"))), text) for name, text in items.items()]


@torch.no_grad()
def evaluate(model, samples, device) -> float:
    model.eval()
    total = 0.0
    for x, text in samples:
        hyp = greedy(model(x[None].to(device)))[0]
        total += cer(text, hyp)
    model.train()
    return total / max(1, len(samples))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--adim", type=int, default=20000)
    ap.add_argument("--batch", type=int, default=48)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--isci", type=int, default=6)
    args = ap.parse_args()

    torch.manual_seed(SEED)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    lines = code_lines()
    rng = random.Random(SEED)
    rng.shuffle(lines)
    val_lines, train_lines = lines[:500], lines[500:]
    print(f"{len(train_lines)} egitim satiri, {len(val_lines)} sentetik dogrulama satiri", flush=True)

    val_renderer = Renderer(random.Random(SEED + 1))
    np.random.seed(SEED)
    val = [(to_tensor(val_renderer.render(t)), t) for t in val_lines]
    real = real_set()
    print(f"gercek fotograf satiri: {len(real)}", flush=True)

    loader = torch.utils.data.DataLoader(Synthetic(train_lines, SEED), batch_size=args.batch,
                                         num_workers=args.isci, collate_fn=collate, persistent_workers=True)
    model = CRNN().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=args.adim, pct_start=0.05)
    ctc = nn.CTCLoss(blank=0, zero_infinity=True)
    OUT.mkdir(parents=True, exist_ok=True)
    best, log = math.inf, []
    start = time.time()
    for step, (images, targets, lengths, _) in enumerate(loader, 1):
        # bf16 denendi: LSTM'de yavasladi (0.65 sn/adim, fp32 0.34 sn).
        logits = model(images.to(device))
        logp = F.log_softmax(logits, -1).permute(1, 0, 2)
        steps = torch.full((logits.shape[0],), logits.shape[1], dtype=torch.long)
        loss = ctc(logp, targets.to(device), steps, lengths)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step()
        sched.step()
        if step % 1000 == 0 or step == args.adim:
            v = evaluate(model, val, device)
            g = evaluate(model, real, device) if real else float("nan")
            log.append({"adim": step, "kayip": float(loss), "sentetik_cer": v, "gercek_cer": g})
            print(f"adim {step} kayip {loss:.3f} sentetik CER {v:.4f} gercek CER {g:.4f} "
                  f"({(time.time() - start) / 60:.1f} dk)", flush=True)
            if v < best:
                best = v
                torch.save(model.state_dict(), OUT / "kod_ocr.pt")
        if step >= args.adim:
            break

    model.load_state_dict(torch.load(OUT / "kod_ocr.pt", map_location=device))
    model.eval().cpu()
    torch.onnx.export(model, torch.zeros(1, 3, HEIGHT, 320), OUT / "kod_ocr.onnx", input_names=["x"],
                      output_names=["logits"], dynamic_axes={"x": {3: "w"}, "logits": {1: "t"}},
                      opset_version=17, dynamo=False)
    (OUT / "keys.json").write_text(json.dumps(KEYS, ensure_ascii=False), encoding="utf-8")
    (OUT / "egitim.json").write_text(json.dumps(log, indent=2), encoding="utf-8")
    print(f"Yazildi -> {OUT}", flush=True)


if __name__ == "__main__":
    main()
