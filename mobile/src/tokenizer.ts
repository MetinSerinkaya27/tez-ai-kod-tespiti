// UniXcoder (RoBERTa) tokenizer'inin cihaz ici karsiligi: ByteLevel on islem ve BPE.
// Veri (sozluk, merges) parametre olarak verilir; Metro ve Node ayni kodu kullanir.

export type TokenizerData = { vocab: string[]; merges: string[] };

export type TokenizerConfig = {
  maxLength: number;
  headFrac: number;
  specialTokens: { cls: number; sep: number; pad: number; unk: number; mask: number };
};

export type Tokenizer = {
  /** [CLS] + kesilmis tokenlar + [SEP] */
  encode: (code: string) => number[];
  /** Ozel token eklemeden, kesmeden */
  tokenize: (code: string) => number[];
};

const ADDED_TOKENS = ['<s>', '<pad>', '</s>', '<unk>', '<mask>'];

function makeClassifier(): { isLetter: (c: string) => boolean; isNumber: (c: string) => boolean } {
  try {
    const letter = new RegExp('^\\p{L}$', 'u');
    const number = new RegExp('^\\p{N}$', 'u');
    return { isLetter: (c) => letter.test(c), isNumber: (c) => number.test(c) };
  } catch {
    // \p{} desteklenmiyorsa buyuk/kucuk harfi olan ASCII disi karakterler harf sayilir.
    return {
      isLetter: (c) => c.toLowerCase() !== c.toUpperCase(),
      isNumber: () => false,
    };
  }
}

const unicodeClass = makeClassifier();

function isSpaceCode(cp: number): boolean {
  return (cp >= 9 && cp <= 13) || cp === 32 || cp === 0x85 || cp === 0xa0 || cp === 0x1680
    || (cp >= 0x2000 && cp <= 0x200a) || cp === 0x2028 || cp === 0x2029 || cp === 0x202f
    || cp === 0x205f || cp === 0x3000;
}

function isLetterCode(cp: number, c: string): boolean {
  if (cp < 128) return (cp >= 65 && cp <= 90) || (cp >= 97 && cp <= 122);
  return unicodeClass.isLetter(c);
}

function isNumberCode(cp: number, c: string): boolean {
  if (cp < 128) return cp >= 48 && cp <= 57;
  return unicodeClass.isNumber(c);
}

type CharKind = 0 | 1 | 2 | 3; // bosluk, harf, sayi, diger

// GPT-2 kalibi: 's|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+
export function splitPieces(text: string): string[] {
  const chars = Array.from(text);
  const kinds: CharKind[] = chars.map((c) => {
    const cp = c.codePointAt(0) as number;
    if (isSpaceCode(cp)) return 0;
    if (isLetterCode(cp, c)) return 1;
    if (isNumberCode(cp, c)) return 2;
    return 3;
  });
  const n = chars.length;
  const out: string[] = [];
  let i = 0;
  while (i < n) {
    if (chars[i] === "'") {
      const a = chars[i + 1];
      const b = chars[i + 2];
      let len = 0;
      if (a === 's' || a === 't' || a === 'm' || a === 'd') len = 2;
      else if ((a === 'r' && b === 'e') || (a === 'v' && b === 'e') || (a === 'l' && b === 'l')) {
        len = 3;
      }
      if (len) {
        out.push(chars.slice(i, i + len).join(''));
        i += len;
        continue;
      }
    }
    const start = chars[i] === ' ' && i + 1 < n && kinds[i + 1] !== 0 ? i + 1 : i;
    const kind = kinds[start];
    if (kind !== 0) {
      let end = start + 1;
      while (end < n && kinds[end] === kind) end += 1;
      out.push(chars.slice(i, end).join(''));
      i = end;
      continue;
    }
    let end = i;
    while (end < n && kinds[end] === 0) end += 1;
    // \s+(?!\S): ardindan bosluk olmayan karakter gelirse son bosluk disarida birakilir.
    if (end < n && end - i > 1) end -= 1;
    out.push(chars.slice(i, end).join(''));
    i = end;
  }
  return out;
}

function utf8Bytes(text: string): number[] {
  const out: number[] = [];
  for (const c of text) {
    let cp = c.codePointAt(0) as number;
    if (cp >= 0xd800 && cp <= 0xdfff) cp = 0xfffd;
    if (cp < 0x80) out.push(cp);
    else if (cp < 0x800) out.push(0xc0 | (cp >> 6), 0x80 | (cp & 63));
    else if (cp < 0x10000) {
      out.push(0xe0 | (cp >> 12), 0x80 | ((cp >> 6) & 63), 0x80 | (cp & 63));
    } else {
      out.push(0xf0 | (cp >> 18), 0x80 | ((cp >> 12) & 63), 0x80 | ((cp >> 6) & 63),
        0x80 | (cp & 63));
    }
  }
  return out;
}

function byteTable(): string[] {
  const table = new Array<string>(256);
  const printable = (b: number) => (b >= 33 && b <= 126) || (b >= 161 && b <= 172)
    || (b >= 174 && b <= 255);
  let extra = 0;
  for (let b = 0; b < 256; b += 1) {
    if (printable(b)) {
      table[b] = String.fromCharCode(b);
    } else {
      table[b] = String.fromCharCode(256 + extra);
      extra += 1;
    }
  }
  return table;
}

function roundHalfEven(x: number): number {
  const down = Math.floor(x);
  const diff = x - down;
  if (diff > 0.5) return down + 1;
  if (diff < 0.5) return down;
  return down % 2 === 0 ? down : down + 1;
}

/** Python'daki head_tail kesmesi: bastan round(max*frac) token, kalani sondan. */
export function truncateIds(ids: number[], maxTokens: number, headFrac: number): number[] {
  if (ids.length <= maxTokens) return ids;
  const nHead = Math.min(maxTokens, Math.max(0, roundHalfEven(maxTokens * headFrac)));
  const nTail = maxTokens - nHead;
  return ids.slice(0, nHead).concat(nTail ? ids.slice(ids.length - nTail) : []);
}

export function createTokenizer(data: TokenizerData, config: TokenizerConfig): Tokenizer {
  const vocab = new Map<string, number>();
  data.vocab.forEach((tok, id) => vocab.set(tok, id));
  const ranks = new Map<string, number>();
  data.merges.forEach((pair, rank) => ranks.set(pair, rank));
  const table = byteTable();
  const cache = new Map<string, string[]>();

  const bpe = (word: string): string[] => {
    const hit = cache.get(word);
    if (hit) return hit;
    let parts = Array.from(word);
    while (parts.length > 1) {
      let best = Infinity;
      let first = '';
      let second = '';
      for (let k = 0; k + 1 < parts.length; k += 1) {
        const rank = ranks.get(`${parts[k]} ${parts[k + 1]}`);
        if (rank !== undefined && rank < best) {
          best = rank;
          first = parts[k];
          second = parts[k + 1];
        }
      }
      if (best === Infinity) break;
      const merged: string[] = [];
      let k = 0;
      while (k < parts.length) {
        if (k + 1 < parts.length && parts[k] === first && parts[k + 1] === second) {
          merged.push(first + second);
          k += 2;
        } else {
          merged.push(parts[k]);
          k += 1;
        }
      }
      parts = merged;
    }
    cache.set(word, parts);
    return parts;
  };

  const encodePlain = (text: string, out: number[]): void => {
    for (const piece of splitPieces(text)) {
      const word = utf8Bytes(piece).map((b) => table[b]).join('');
      for (const tok of bpe(word)) {
        out.push(vocab.get(tok) ?? config.specialTokens.unk);
      }
    }
  };

  const tokenize = (code: string): number[] => {
    const out: number[] = [];
    let start = 0;
    while (start < code.length) {
      let at = -1;
      let found = '';
      for (const tok of ADDED_TOKENS) {
        const k = code.indexOf(tok, start);
        if (k >= 0 && (at < 0 || k < at)) {
          at = k;
          found = tok;
        }
      }
      if (at < 0) {
        encodePlain(code.slice(start), out);
        break;
      }
      let before = code.slice(start, at);
      // <mask> soldaki boslugu yutar (lstrip).
      if (found === '<mask>') before = before.replace(/\s+$/, '');
      if (before) encodePlain(before, out);
      out.push(vocab.get(found) as number);
      start = at + found.length;
    }
    return out;
  };

  const encode = (code: string): number[] => {
    const { cls, sep } = config.specialTokens;
    const body = truncateIds(tokenize(code), config.maxLength - 2, config.headFrac);
    return [cls, ...body, sep];
  };

  return { encode, tokenize };
}
