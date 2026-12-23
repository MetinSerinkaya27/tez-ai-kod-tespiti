// Sozcuksel stil profili: src/tez/stylometry.py'nin birebir TypeScript karsiligi.
// Girdi normalize edilmis koddur (prepareCode ciktisi); referans dagilimlari
// (assets/stil/referans.json) egitim verisinde ayni bicimde hesaplandi.
// Esitlik: uzunluklar kod noktasi sayisi, bosluk yalnizca ' ', \t, \f, \v.
// Dogrulama (mobile/ altinda): node test/stylometry.ts

export const STYLE_FEATURES = [
  'satir_sayisi',
  'satir_uzunlugu_max',
  'girinti_derinligi_max',
  'ad_uzunlugu_ort',
  'ad_cesitliligi',
  'tip_ipucu_var',
  'fstring_var',
  'eski_bicimlendirme_var',
  'is_none_var',
] as const;

export type StyleFeature = (typeof STYLE_FEATURES)[number];
export type StyleValues = Record<StyleFeature, number>;

type Tok = {
  kind: 'name' | 'str' | 'num' | 'op' | 'comment' | 'cont';
  text: string;
  line: number;
  depth: number;
  triple?: boolean;
  prefix?: string;
  newlines?: number;
};

const WS = new Set([' ', '\t', '\f', '\v']);
const STR_PREFIXES = new Set(['r', 'u', 'b', 'f', 'br', 'rb', 'fr', 'rf']);
const OPS3 = new Set(['**=', '//=', '>>=', '<<=', '...']);
const OPS2 = new Set([
  '->', '==', '!=', '<=', '>=', '**', '//', '<<', '>>', ':=', '+=', '-=',
  '*=', '/=', '%=', '&=', '|=', '^=', '@=',
]);
const KEYWORDS = new Set([
  'False', 'None', 'True', 'and', 'as', 'assert', 'async', 'await', 'break',
  'class', 'continue', 'def', 'del', 'elif', 'else', 'except', 'finally', 'for',
  'from', 'global', 'if', 'import', 'in', 'is', 'lambda', 'nonlocal', 'not', 'or',
  'pass', 'raise', 'return', 'try', 'while', 'with', 'yield',
  'match', 'case', 'type', '_',
]);

function isIdentStart(c: string): boolean {
  return (
    c === '_' || (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c.codePointAt(0) ?? 0) > 127
  );
}

function isIdentPart(c: string): boolean {
  return isIdentStart(c) || (c >= '0' && c <= '9');
}

function isDigit(c: string | undefined): boolean {
  return c !== undefined && c >= '0' && c <= '9';
}

function lstripWs(s: string[]): string[] {
  let i = 0;
  while (i < s.length && WS.has(s[i])) i += 1;
  return s.slice(i);
}

function rstripWs(s: string[]): string[] {
  let j = s.length;
  while (j > 0 && WS.has(s[j - 1])) j -= 1;
  return s.slice(0, j);
}

function slice(ch: string[], a: number, b: number): string {
  return ch.slice(a, b).join('');
}

// Python tarafindaki lex() ile ayni kurallar; ch kod noktasi dizisidir.
function lex(ch: string[]): Tok[] {
  const toks: Tok[] = [];
  const n = ch.length;
  let i = 0;
  let line = 0;
  let depth = 0;
  while (i < n) {
    let c = ch[i];
    if (c === '\n') {
      line += 1;
      i += 1;
      continue;
    }
    if (WS.has(c) || c === '\r') {
      i += 1;
      continue;
    }
    if (c === '\\' && i + 1 < n && ch[i + 1] === '\n') {
      toks.push({ kind: 'cont', text: '\\', line, depth });
      i += 2;
      line += 1;
      continue;
    }
    if (c === '#') {
      let j = i;
      while (j < n && ch[j] !== '\n') j += 1;
      toks.push({ kind: 'comment', text: slice(ch, i, j), line, depth });
      i = j;
      continue;
    }
    let prefix = '';
    const start = i;
    if (isIdentStart(c)) {
      let j = i;
      while (j < n && isIdentPart(ch[j])) j += 1;
      const word = slice(ch, i, j);
      if (j < n && (ch[j] === "'" || ch[j] === '"') && STR_PREFIXES.has(word.toLowerCase())) {
        prefix = word.toLowerCase();
        i = j;
        c = ch[i];
      } else {
        toks.push({ kind: 'name', text: word, line, depth });
        i = j;
        continue;
      }
    }
    if (c === "'" || c === '"') {
      const triple = ch[i + 1] === c && ch[i + 2] === c;
      let j = i + (triple ? 3 : 1);
      const startLine = line;
      while (j < n) {
        const d = ch[j];
        if (d === '\\') {
          if (j + 1 < n && ch[j + 1] === '\n') line += 1;
          j += 2;
          continue;
        }
        if (triple) {
          if (ch[j] === c && ch[j + 1] === c && ch[j + 2] === c) {
            j += 3;
            break;
          }
          if (d === '\n') line += 1;
          j += 1;
        } else {
          if (d === c) {
            j += 1;
            break;
          }
          if (d === '\n') break;
          j += 1;
        }
      }
      if (j > n) j = n;
      let newlines = 0;
      for (let k = start; k < j; k += 1) if (ch[k] === '\n') newlines += 1;
      toks.push({ kind: 'str', text: slice(ch, start, j), line: startLine, depth, triple, prefix, newlines });
      i = j;
      continue;
    }
    if (isDigit(c) || (c === '.' && isDigit(ch[i + 1]))) {
      let j = i;
      while (j < n && (isIdentPart(ch[j]) || ch[j] === '.')) j += 1;
      toks.push({ kind: 'num', text: slice(ch, i, j), line, depth });
      i = j;
      continue;
    }
    const three = slice(ch, i, i + 3);
    const two = slice(ch, i, i + 2);
    const op = OPS3.has(three) ? three : OPS2.has(two) ? two : c;
    toks.push({ kind: 'op', text: op, line, depth });
    if (op === '(' || op === '[' || op === '{') depth += 1;
    else if (op === ')' || op === ']' || op === '}') depth = Math.max(0, depth - 1);
    i += Array.from(op).length;
  }
  return toks;
}

function indentWidth(line: string[]): number {
  let w = 0;
  for (const c of line) {
    if (c === ' ') w += 1;
    else if (c === '\t') w = (Math.floor(w / 8) + 1) * 8;
    else if (c === '\f' || c === '\v') continue;
    else break;
  }
  return w;
}

function maxNesting(lines: string[][], toks: Tok[]): number {
  const firstTok = new Map<number, Tok>();
  const covered = new Set<number>();
  for (const t of toks) {
    if (t.kind === 'cont') {
      covered.add(t.line + 1);
      continue;
    }
    if (!firstTok.has(t.line)) firstTok.set(t.line, t);
    if (t.kind === 'str' && t.triple) {
      for (let k = t.line + 1; k <= t.line + (t.newlines ?? 0); k += 1) covered.add(k);
    }
  }
  const stack = [0];
  let best = 0;
  lines.forEach((line, idx) => {
    const t = firstTok.get(idx);
    if (t === undefined || covered.has(idx) || t.depth > 0 || t.kind === 'comment') return;
    const w = indentWidth(line);
    if (w > stack[stack.length - 1]) {
      stack.push(w);
    } else {
      while (stack.length > 1 && w < stack[stack.length - 1]) stack.pop();
      if (w > stack[stack.length - 1]) stack.push(w);
    }
    best = Math.max(best, stack.length - 1);
  });
  return best;
}

function hasTypeHints(toks: Tok[]): boolean {
  let k = 0;
  while (k < toks.length && !(toks[k].kind === 'name' && toks[k].text === 'def')) k += 1;
  if (k + 2 >= toks.length || toks[k + 2].text !== '(') return false;
  let level = 0;
  for (let j = k + 2; j < toks.length; j += 1) {
    const t = toks[j];
    if (t.kind !== 'op') continue;
    if (t.text === '(' || t.text === '[' || t.text === '{') {
      level += 1;
    } else if (t.text === ')' || t.text === ']' || t.text === '}') {
      level -= 1;
      if (level === 0) return j + 1 < toks.length && toks[j + 1].text === '->';
    } else if (level === 1 && t.text === ':') {
      return true;
    }
  }
  return false;
}

const div = (a: number, b: number) => (b ? a / b : 0);

export function styleFeatures(input: string): StyleValues {
  const code = input.replace(/\r\n/g, '\n').replace(/\r/g, '\n');
  const ch = Array.from(code);
  const lines: string[][] = [[]];
  for (const c of ch) {
    if (c === '\n') lines.push([]);
    else lines[lines.length - 1].push(c);
  }
  while (lines.length > 0 && lstripWs(lines[lines.length - 1]).length === 0) lines.pop();
  const toks = lex(ch);
  const nonblank = lines.filter((l) => lstripWs(l).length > 0);
  const full = nonblank.map((l) => rstripWs(l).length);

  const names = toks.filter((t) => t.kind === 'name' && !KEYWORDS.has(t.text)).map((t) => t.text);
  const uniq = [...new Set(names)];

  let fstring = false;
  let oldFmt = false;
  let isNone = false;
  toks.forEach((t, k) => {
    const prev = k > 0 ? toks[k - 1] : undefined;
    const next = k + 1 < toks.length ? toks[k + 1] : undefined;
    if (t.kind === 'str' && (t.prefix ?? '').includes('f')) fstring = true;
    if (t.kind === 'op' && t.text === '%' && prev?.kind === 'str') oldFmt = true;
    if (t.kind === 'name' && t.text === 'format' && prev?.text === '.' && next?.text === '(') {
      oldFmt = true;
    }
    if (t.kind === 'name' && t.text === 'is' && next !== undefined) {
      let after = next;
      if (next.kind === 'name' && next.text === 'not' && k + 2 < toks.length) after = toks[k + 2];
      if (after.kind === 'name' && after.text === 'None') isNone = true;
    }
  });

  return {
    satir_sayisi: nonblank.length,
    satir_uzunlugu_max: full.length > 0 ? Math.max(...full) : 0,
    girinti_derinligi_max: maxNesting(lines, toks),
    ad_uzunlugu_ort: div(
      uniq.reduce((s, u) => s + Array.from(u).length, 0),
      uniq.length,
    ),
    ad_cesitliligi: div(uniq.length, names.length),
    tip_ipucu_var: hasTypeHints(toks) ? 1 : 0,
    fstring_var: fstring ? 1 : 0,
    eski_bicimlendirme_var: oldFmt ? 1 : 0,
    is_none_var: isNone ? 1 : 0,
  };
}

// --- Referansla karsilastirma (assets/stil/referans.json) ---

type Dagilim = { q25: number; medyan: number; q75: number; ort: number; var_payi: number };

export type StilReferans = {
  n_insan: number;
  n_ai: number;
  esik_insan: number;
  esik_ai: number;
  ozellikler: {
    ad: string;
    etiket: string;
    tur: 'sayi' | 'ondalik' | 'oran' | 'ikili';
    auc: number;
    insan: Dagilim;
    ai: Dagilim;
    kesimler: number[];
    ai_payi: number[];
  }[];
};

export type Yon = 'insan' | 'ai' | 'notr';

export type StilSatiri = {
  ad: string;
  etiket: string;
  tur: StilReferans['ozellikler'][number]['tur'];
  deger: number;
  insan: Dagilim;
  ai: Dagilim;
  auc: number;
  // Degerin bulundugu kutuda egitim verisindeki AI payi (0-1).
  aiPayi: number;
  yon: Yon;
};

export function binIndex(cuts: number[], value: number): number {
  return cuts.filter((c) => value >= c).length;
}

export function styleProfile(code: string, ref: StilReferans): StilSatiri[] {
  const values = styleFeatures(code) as Record<string, number>;
  return ref.ozellikler
    .filter((o) => o.ad in values)
    .map((o) => {
      const deger = values[o.ad];
      const aiPayi = o.ai_payi[binIndex(o.kesimler, deger)] ?? 0.5;
      const yon: Yon = aiPayi >= ref.esik_ai ? 'ai' : aiPayi <= ref.esik_insan ? 'insan' : 'notr';
      return { ad: o.ad, etiket: o.etiket, tur: o.tur, deger, insan: o.insan, ai: o.ai, auc: o.auc, aiPayi, yon };
    });
}
