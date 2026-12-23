// PaddleOCR tanima modelinin cikisini metne cevirir (CTC acgozlu cozme).

// Cince-Ingilizce sozlukte parantez gibi isaretlerin tam genislik surumleri de var; Hermes'te
// String.normalize her zaman bulunmadigi icin NFKC'nin gereken kismi elle yapilir.
export function toHalfWidth(text: string): string {
  let out = '';
  for (const ch of text) {
    const code = ch.charCodeAt(0);
    if (code >= 0xff01 && code <= 0xff5e) out += String.fromCharCode(code - 0xfee0);
    else if (code === 0x3000) out += ' ';
    else out += ch;
  }
  return out;
}

export type DecodedChar = { ch: string; conf: number; step: number };

// probs: [adim x sinif] satir satir (softmax olasiliklari); 0. sinif bos. keys[i-1] i. sinifin
// karakteri. Her karakterin guveni ve ilk goruldugu adimin orani (0-1, girdi genisligine gore).
export function ctcDecodeChars(probs: ArrayLike<number>, steps: number, classes: number, keys: string[]): DecodedChar[] {
  const out: DecodedChar[] = [];
  let previous = 0;
  for (let t = 0; t < steps; t++) {
    let best = 0;
    let bestValue = -Infinity;
    const base = t * classes;
    for (let c = 0; c < classes; c++) {
      const value = probs[base + c];
      if (value > bestValue) {
        bestValue = value;
        best = c;
      }
    }
    if (best !== 0 && best !== previous) {
      out.push({ ch: toHalfWidth(keys[best - 1] ?? ''), conf: bestValue, step: (t + 0.5) / steps });
    }
    previous = best;
  }
  return out;
}

export function ctcDecode(probs: ArrayLike<number>, steps: number, classes: number, keys: string[]): string {
  return ctcDecodeChars(probs, steps, classes, keys).map((c) => c.ch).join('');
}
