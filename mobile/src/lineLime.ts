// Satir duzeyinde LIME: telefonda satir bazli isi haritasi icin.
// Python tarafindaki explain_code ile ayni ornekleme ve cekirdek; birim token yerine satir,
// cunku her ornek bir model cagrisi ve telefonda 300 cagri fazla uzun surer.

export type LineScore = { line: string; weight: number; level: 'yok' | 'dusuk' | 'orta' | 'yuksek' };

export type LineLimeResult = { lines: LineScore[]; samples: number };

const KERNEL_WIDTH = 25;
const RIDGE_ALPHA = 1;
const LEVEL_HIGH = 0.5;
const LEVEL_MID = 0.15;
// Olasiliga bundan az etki eden satir, gorece en yuksek olsa bile dusuk sayilir.
const MIN_EFFECT = 0.03;
const SAMPLES_PER_LINE = 3;
const MIN_SAMPLES = 30;
const MAX_SAMPLES = 90;

function mulberry32(seed: number): () => number {
  let a = seed;
  return () => {
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function cosineDistanceToAllOnes(row: number[]): number {
  const kept = row.reduce((sum, v) => sum + v, 0);
  if (kept === 0) return 1;
  return 1 - kept / Math.sqrt(kept * row.length);
}

// Agirlikli ridge regresyonu (kesisimli); dogrusal sistem Gauss eliminasyonuyla cozulur.
export function weightedRidge(X: number[][], y: number[], w: number[], alpha: number): number[] {
  const d = X[0].length;
  const total = w.reduce((sum, v) => sum + v, 0);
  const xMean = new Array<number>(d).fill(0);
  let yMean = 0;
  X.forEach((row, i) => {
    row.forEach((v, j) => (xMean[j] += (w[i] * v) / total));
    yMean += (w[i] * y[i]) / total;
  });

  const A = Array.from({ length: d }, () => new Array<number>(d + 1).fill(0));
  X.forEach((row, i) => {
    for (let a = 0; a < d; a++) {
      const xa = row[a] - xMean[a];
      for (let b = 0; b < d; b++) A[a][b] += w[i] * xa * (row[b] - xMean[b]);
      A[a][d] += w[i] * xa * (y[i] - yMean);
    }
  });
  for (let a = 0; a < d; a++) A[a][a] += alpha;

  for (let col = 0; col < d; col++) {
    let pivot = col;
    for (let r = col + 1; r < d; r++) if (Math.abs(A[r][col]) > Math.abs(A[pivot][col])) pivot = r;
    [A[col], A[pivot]] = [A[pivot], A[col]];
    for (let r = 0; r < d; r++) {
      if (r === col) continue;
      const factor = A[r][col] / A[col][col];
      for (let c = col; c <= d; c++) A[r][c] -= factor * A[col][c];
    }
  }
  return A.map((row, i) => row[d] / row[i]);
}

function levelOf(weight: number, peak: number): LineScore['level'] {
  if (weight < MIN_EFFECT || peak <= 0) return 'dusuk';
  const ratio = weight / peak;
  if (ratio >= LEVEL_HIGH) return 'yuksek';
  return ratio >= LEVEL_MID ? 'orta' : 'dusuk';
}

export async function explainLines(
  code: string,
  predict: (code: string) => Promise<number>,
  onProgress?: (done: number, total: number) => void,
  seed = 42,
): Promise<LineLimeResult> {
  const lines = code.replace(/\n$/, '').split('\n');
  const units = lines.flatMap((line, i) => (line.trim() ? [i] : []));
  const d = units.length;
  const samples = Math.min(MAX_SAMPLES, Math.max(MIN_SAMPLES, d * SAMPLES_PER_LINE));
  const random = mulberry32(seed);

  const data: number[][] = [new Array<number>(d).fill(1)];
  for (let s = 1; s < samples; s++) {
    const row = new Array<number>(d).fill(1);
    const order = units.map((_, j) => j);
    for (let j = order.length - 1; j > 0; j--) {
      const k = Math.floor(random() * (j + 1));
      [order[j], order[k]] = [order[k], order[j]];
    }
    const removed = 1 + Math.floor(random() * d);
    order.slice(0, removed).forEach((j) => (row[j] = 0));
    data.push(row);
  }

  const probs: number[] = [];
  for (let s = 0; s < samples; s++) {
    const dropped = new Set(units.filter((_, j) => data[s][j] === 0));
    const kept = lines.filter((_, i) => !dropped.has(i)).join('\n');
    probs.push(kept.trim() ? await predict(`${kept}\n`) : 0.5);
    onProgress?.(s + 1, samples);
  }

  const weights = data.map((row) => {
    const distance = cosineDistanceToAllOnes(row) * 100;
    return Math.sqrt(Math.exp(-(distance * distance) / (KERNEL_WIDTH * KERNEL_WIDTH)));
  });
  const beta = weightedRidge(data, probs, weights, RIDGE_ALPHA);
  const peak = Math.max(...beta, 0);
  const byLine = new Map(units.map((lineIndex, j) => [lineIndex, beta[j]]));
  return {
    samples,
    lines: lines.map((line, i) => {
      const weight = byLine.get(i);
      return weight === undefined
        ? { line, weight: 0, level: 'yok' as const }
        : { line, weight, level: levelOf(weight, peak) };
    }),
  };
}
