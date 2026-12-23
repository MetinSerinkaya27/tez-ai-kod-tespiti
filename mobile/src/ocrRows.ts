// ML Kit tek basina duran kisa parcalari (hizalama bosluklu "y  =  h_init" icindeki "y",
// "v_init =   0" icindeki "0") hic satir olarak bulmuyor. Kutular satir satir gruplanir; her
// kutu ayri okunur, kutular arasindaki ve satir basindaki genis bosluklar da ayrica okunup
// bulunan metin araya eklenir. Kutunun payi komsu kutuya tasmaz (yoksa komsunun harfi iki kez
// okunuyordu: "= h_h_init"). Bu dosya saftir; kirpma ve model paddle.ts'te.
import type { Corners } from './paddle';

export type Point = [number, number];

export type Word = { text: string; left: number };

export type DetectedLine = {
  text: string;
  left: number;
  top: number;
  height: number;
  width: number;
  corners: Corners;
  words?: Word[];
};

// Okunacak bolge: koseler + satir yonunde sola/saga pay (piksel).
export type ReadRegion = { corners: Corners; padLeft: number; padRight: number };

// Okunan her karakter: kendisi, guveni ve bolge genisligine gore konumu (0 sol, 1 sag; pay dahil).
export type ReadChar = { ch: string; conf: number; at: number };

// Bosluk bolgesi baglam icin komsu kutulara biraz tasar; yalnizca [keepFrom, keepTo] araligina
// (bolge genisligine gore 0-1) dusen karakterler alinir.
type Part = { kind: 'box' | 'gap'; region: ReadRegion; line?: DetectedLine; keepFrom?: number; keepTo?: number };

export type RowPlan = { number?: DetectedLine; parts: Part[]; charWidth: number };

// Bosluk bu kadar karakter genisliginden darsa okunmaz.
const GAP_MIN_CHARS = 1.5;
// Tek basina duran karakter (ozellikle VS Code yazi tipinin cizgili sifiri) bos bir kirpintida
// kararsiz okunuyor ("0" -> "e"); komsu kutulardan bu kadar karakter baglam olarak eklenir,
// ama komsu kutunun kenarina bu kadar yakin okunan karakter komsuya aittir ve atilir.
const GAP_CONTEXT = 1.2;
const GAP_MARGIN = 0.2;
// Kutu payi: komsuya bosluk bu kadar karakterden azsa pay verilmez, yoksa boslugun yarisi
// (en fazla satir yuksekligi; tek basina kutuda satir yuksekligi).
const PAD_MIN_GAP = 0.5;
const ROW_TOLERANCE = 0.6;
// Bosluktan gelen karakter ancak bu guvenle alinir; kutu ucundaki daha dusuk guvenli karakter
// komsudan tasan parcadir.
const GAP_CONFIDENCE = 0.8;
const EDGE_CONFIDENCE = 0.5;

const ONLY_NUMBER = /^\d{1,3}$/;

function median(values: number[]): number {
  if (values.length === 0) return 0;
  const sorted = [...values].sort((a, b) => a - b);
  return sorted[Math.floor(sorted.length / 2)];
}

function direction(line: DetectedLine): Point {
  const [tl, tr] = line.corners;
  const length = Math.hypot(tr[0] - tl[0], tr[1] - tl[1]) || 1;
  return [(tr[0] - tl[0]) / length, (tr[1] - tl[1]) / length];
}

const shift = (p: Point, u: Point, d: number): Point => [p[0] + u[0] * d, p[1] + u[1] * d];

export function charWidthOf(lines: DetectedLine[]): number {
  const long = lines.filter((l) => l.text.trim().length >= 3);
  return median((long.length ? long : lines).map((l) => l.width / Math.max(1, l.text.trim().length)));
}

export function planRows(lines: DetectedLine[]): RowPlan[] {
  if (lines.length === 0) return [];
  const lineHeight = median(lines.map((l) => l.height));
  const charWidth = charWidthOf(lines);
  const rows: DetectedLine[][] = [];
  for (const line of [...lines].sort((a, b) => a.top - b.top)) {
    const center = line.top + line.height / 2;
    const row = rows.find((r) => Math.abs(r[0].top + r[0].height / 2 - center) < ROW_TOLERANCE * lineHeight);
    if (row) row.push(line);
    else rows.push([line]);
  }
  const split = rows.map((row) => {
    const sorted = row.sort((a, b) => a.left - b.left);
    const hasNumber = sorted.length > 1 && ONLY_NUMBER.test(sorted[0].text.trim());
    return { number: hasNumber ? sorted[0] : undefined, boxes: hasNumber ? sorted.slice(1) : sorted };
  });
  // Kod sutununun sol kenari: satir numarasi olmayan ilk kutularin en solu.
  const codeStarts = split.filter((r) => !(r.boxes.length === 1 && ONLY_NUMBER.test(r.boxes[0].text.trim())));
  const leftEdge = Math.min(...(codeStarts.length ? codeStarts : split).map((r) => r.boxes[0].left));

  return split.map(({ number, boxes }) => {
    const parts: Part[] = [];
    boxes.forEach((box, i) => {
      const u = direction(box);
      const [tl, tr, br, bl] = box.corners;
      const height = Math.hypot(bl[0] - tl[0], bl[1] - tl[1]) || box.height;
      // Soldaki komsu: onceki kutu, satir numarasi ya da (ilk kutuda) kod sutununun kenari.
      const previous = i > 0 ? boxes[i - 1] : number;
      let gapLeft: number;
      let leftCorners: [Point, Point] | null = null;
      if (previous) {
        gapLeft = box.left - (previous.left + previous.width);
        leftCorners = [previous.corners[1] as Point, previous.corners[2] as Point];
      } else {
        // Satir numarasi yoksa bosluk kod sutununun bir karakter solundan baslar.
        gapLeft = box.left - leftEdge + charWidth;
        leftCorners = [shift(tl as Point, u, -gapLeft), shift(bl as Point, u, -gapLeft)];
      }
      const readGap = gapLeft > GAP_MIN_CHARS * charWidth;
      if (readGap) {
        // Solda gercek komsu yoksa (kod sutunu kenari) baglam eklenmez.
        const before = previous ? GAP_CONTEXT * charWidth : 0;
        const after = GAP_CONTEXT * charWidth;
        const total = before + gapLeft + after;
        parts.push({
          kind: 'gap',
          region: {
            corners: [
              shift(leftCorners[0], u, -before),
              shift(tl as Point, u, after),
              shift(bl as Point, u, after),
              shift(leftCorners[1], u, -before),
            ],
            padLeft: 0,
            padRight: 0,
          },
          keepFrom: (before + (previous ? GAP_MARGIN * charWidth : 0)) / total,
          keepTo: (before + gapLeft - GAP_MARGIN * charWidth) / total,
        });
      }
      const next = boxes[i + 1];
      const gapRight = next ? next.left - (box.left + box.width) : Infinity;
      const pad = (gap: number) => (gap < PAD_MIN_GAP * charWidth ? 0 : Math.min(height, gap / 2));
      // Solda komsu yoksa ve bosluk okunmuyorsa eski davranis: satir yuksekligi kadar pay
      // (bastaki ")" gibi karakterler kesilmesin).
      const padLeft = previous || readGap ? pad(gapLeft) : height;
      parts.push({
        kind: 'box',
        line: box,
        region: { corners: [tl, tr, br, bl] as Corners, padLeft, padRight: pad(gapRight) },
      });
    });
    return { number, parts, charWidth };
  });
}

export function regionsOf(plans: RowPlan[]): ReadRegion[] {
  return plans.flatMap((p) => p.parts.map((part) => part.region));
}

// Bolgedeki karakterin x konumu (sol-ust ile sag-ust kose arasinda, pay dahil).
function xOf(region: ReadRegion, at: number): number {
  const [tl, tr] = region.corners;
  const u = (() => {
    const length = Math.hypot(tr[0] - tl[0], tr[1] - tl[1]) || 1;
    return [(tr[0] - tl[0]) / length, (tr[1] - tl[1]) / length] as Point;
  })();
  const start = shift(tl as Point, u, -region.padLeft);
  const end = shift(tr as Point, u, region.padRight);
  return start[0] + (end[0] - start[0]) * at;
}

function cleanBox(chars: ReadChar[]): string {
  const kept = [...chars];
  if (kept.length > 1 && kept[0].ch.trim() && kept[0].conf < EDGE_CONFIDENCE) kept.shift();
  const last = kept[kept.length - 1];
  if (kept.length > 1 && last.ch.trim() && last.conf < EDGE_CONFIDENCE) kept.pop();
  return kept.map((c) => c.ch).join('').trim();
}

const GAP_JUNK = /^[\s|│¦]+$/;

// Komsu kutularin payi boslugun yarisina kadar uzanir; egik fotografta ML Kit satiri bolunce
// ayni karakterler ("=", '""') hem kutudan hem bosluktan okunuyordu. Boslugun basi soldaki
// kutunun sonuyla, sonu sagdaki kutunun basiyla ortusuyorsa o kisim atilir (bosluklar
// yok sayilarak karsilastirilir).
function trimOverlap(chars: ReadChar[], before: string, after: string): ReadChar[] {
  const prev = before.replace(/\s+/g, '');
  const next = after.replace(/\s+/g, '');
  const text = chars.map((c) => c.ch).join('');
  let head = 0;
  for (let k = text.length; k > 0; k--) {
    if (prev.endsWith(text.slice(0, k))) {
      head = k;
      break;
    }
  }
  let tail = 0;
  for (let k = text.length - head; k > 0; k--) {
    if (next.startsWith(text.slice(text.length - k))) {
      tail = k;
      break;
    }
  }
  return chars.slice(head, chars.length - tail);
}

// Okuma sonuclari (regionsOf sirasiyla) satirlara donusur. Satirin sol konumu, satir basindaki
// bosluktan karakter okunduysa o karakterin yeridir (girinti hesabi buna gore yapilir).
export function assembleRows(plans: RowPlan[], reads: ReadChar[][]): DetectedLine[] {
  let index = 0;
  const out: DetectedLine[] = [];
  for (const plan of plans) {
    // Once kutular, sonra bosluklar: bosluk metni komsu kutularin metniyle karsilastirilir.
    const partReads = plan.parts.map(() => reads[index++] ?? []);
    const boxTexts = plan.parts.map((part, i) =>
      part.kind === 'box' && part.line ? (partReads[i].length > 0 ? cleanBox(partReads[i]) : part.line.text.trim()) : '',
    );
    const texts: string[] = [];
    let left: number | null = null;
    const words: Word[] = [];
    plan.parts.forEach((part, i) => {
      if (part.kind === 'gap') {
        const inside = partReads[i].filter((c) => c.at > (part.keepFrom ?? 0) && c.at < (part.keepTo ?? 1));
        // Bosluk karakterinin guveni dogal olarak dusuk; esik yalnizca gorunur karakterlere.
        const kept = inside.filter((c) => (c.ch === ' ' || c.conf > GAP_CONFIDENCE) && c.ch.charCodeAt(0) >= 32 && c.ch.charCodeAt(0) < 127);
        const visible = trimOverlap(
          kept.filter((c) => !GAP_JUNK.test(c.ch)),
          i > 0 ? boxTexts[i - 1] : '',
          boxTexts[i + 1] ?? '',
        );
        if (visible.length > 0) {
          const from = kept.indexOf(visible[0]);
          const to = kept.indexOf(visible[visible.length - 1]);
          texts.push(kept.slice(from, to + 1).map((c) => c.ch).join(''));
          // CTC konumu karakterin ortasidir; satirin solu yarim karakter geride.
          left ??= xOf(part.region, visible[0].at) - plan.charWidth / 2;
        }
      } else if (part.line) {
        if (boxTexts[i]) texts.push(boxTexts[i]);
        left ??= part.line.left;
        words.push(...(part.line.words ?? []));
      }
    });
    if (texts.length === 0) continue;
    const boxes = plan.parts.flatMap((p) => (p.line ? [p.line] : []));
    if (boxes.length === 0) continue;
    const rowLeft = left ?? boxes[0].left;
    const right = Math.max(...boxes.map((b) => b.left + b.width));
    const top = Math.min(...boxes.map((b) => b.top));
    const first = boxes[0];
    out.push({
      text: texts.join(' '),
      left: rowLeft,
      top,
      height: Math.max(...boxes.map((b) => b.height)),
      width: right - rowLeft,
      corners: first.corners,
      // Satir numarasi ayiklama kelime konumlarini yalnizca metnin ilk kelimesi ML Kit ile
      // ayniysa kullanir.
      words: texts[0].split(/\s+/)[0] === words[0]?.text ? words : undefined,
    });
    if (plan.number) out.push({ ...plan.number, words: plan.number.words });
  }
  return out;
}
