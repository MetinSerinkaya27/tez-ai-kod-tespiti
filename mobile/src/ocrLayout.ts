// OCR satirlarindan kodu yeniden kurar. ML Kit bosluklari atar; Python'da girinti anlam
// tasidigi ve her dilde modelin sinyali oldugu icin satir konumlarindan geri hesaplanir.
// Dil 'python' iken (varsayilan) davranis eskisiyle aynidir. Java/JavaScript/C++ icin
// Python'a ozgu onarimlar (eksik ':' ekleme, ':' sonrasi girinti, def adi birlestirme, eksik '='
// geri koyma, ':' ve '/' bosluk duzeltmeleri) atlanir; satir numarasi ve kilavuz cizgisi
// ayiklama, satir birlestirme, konumdan girinti, karakter ve ad onarimlari ortaktir.
import type { Lang } from './language';
import { unbalancedLines } from './normalizeMulti';

export type OcrWord = { text: string; left: number };

export type OcrLine = {
  text: string;
  left: number;
  top: number;
  height: number;
  width: number;
  words?: OcrWord[];
};

const INDENT_UNIT = 4;
const BLANK_LINE_GAP = 1.7;
const ROW_TOLERANCE = 0.6;

const CHAR_FIXES: [RegExp, string][] = [
  [/[‘’‚′]/g, "'"],
  [/[“”„″]/g, '"'],
  [/[–—−]/g, '-'],
  [/ /g, ' '],
  [/…/g, '...'],
];

function median(values: number[]): number {
  const sorted = [...values].sort((a, b) => a - b);
  return sorted[Math.floor(sorted.length / 2)];
}

export function fixCharacters(text: string): string {
  return CHAR_FIXES.reduce((out, [pattern, value]) => out.replace(pattern, value), text);
}

// Eksik iki noktayi tamamlar: OCR satir sonundaki ':' isaretini sik kacirir.
function restoreColon(text: string): string {
  const compound = /^(def|class|if|elif|else|for|while|try|except|finally|with|async)\b/;
  const open = (text.match(/[([{]/g) ?? []).length - (text.match(/[)\]}]/g) ?? []).length;
  return compound.test(text) && open === 0 && !/[:,\\]$/.test(text) ? `${text}:` : text;
}

const NOT_CALLABLE = new Set(
  ('if elif while for in not and or return yield assert del lambda else with from import is ' +
    'raise except class def').split(' '),
);

// Suslu parantezli dillerde parantezden once boslugu korunan anahtar kelimeler ("if (x)",
// "const [a, b] = ...").
const C_NOT_CALLABLE = new Set(
  ('if for while switch catch return sizeof typeof typeid decltype alignof new delete throw ' +
    'case do else in of instanceof synchronized try await yield function async and or not ' +
    'const let var auto')
    .split(' '),
);

// "len (x)" -> "len(x)": ML Kit kelimeler arasina bosluk koyar; if/return gibileri korunur.
function fixBracketSpacing(line: string, keep: Set<string> = NOT_CALLABLE): string {
  return line.replace(/([A-Za-z_][A-Za-z0-9_]*) +([(\[])/g, (match, word: string, open: string) =>
    keep.has(word) ? match : `${word}${open}`,
  );
}

// Ayni metinde dogru okunmus "sorted_nums" varsa "sorted nums" ve "sorted_ nums" onunla birlesir.
function repairIdentifiers(text: string): string {
  // Alt cizginin yanindaki bosluk her zaman OCR kaynakli: "mean _val" -> "mean_val".
  let out = text
    .replace(/([A-Za-z0-9]) _([A-Za-z0-9])/g, '$1_$2')
    .replace(/([A-Za-z0-9])_ ([A-Za-z0-9])/g, '$1_$2');
  const words = new Set(out.match(/[A-Za-z][A-Za-z0-9]*(?:_[A-Za-z0-9]+)+/g) ?? []);
  for (const word of words) {
    const pattern = word.split('_').join('(?: _ ?| ?_ | )');
    out = out.replace(new RegExp(`\\b${pattern}\\b`, 'gi'), word);
  }
  // "f1atten_dict" -> "flatten_dict": 1/l ve 0/o karisikligi, metinde dogru yazilmis ada gore.
  const known = new Set(out.match(/\b[A-Za-z_][A-Za-z_]{3,}\b/g) ?? []);
  return out.replace(/\b[A-Za-z_][A-Za-z0-9_]*\b/g, (token) => {
    if (!/[01]/.test(token)) return token;
    const candidate = token.replace(/1/g, 'l').replace(/0/g, 'o');
    return known.has(candidate) ? candidate : token;
  });
}

// Egik fotografta uzun bir satir iki parca okunur ve sag parca biraz yukarida kalir;
// dikeyde ortusen parcalar soldan saga tek satirda birlestirilir.
function mergeRows(lines: OcrLine[], lineHeight: number): OcrLine[] {
  const rows: OcrLine[][] = [];
  for (const line of [...lines].sort((a, b) => a.top - b.top)) {
    const center = line.top + line.height / 2;
    const row = rows.find((r) => Math.abs(r[0].top + r[0].height / 2 - center) < ROW_TOLERANCE * lineHeight);
    if (row) row.push(line);
    else rows.push([line]);
  }
  return rows.map((row) => {
    const parts = row.sort((a, b) => a.left - b.left);
    const left = parts[0].left;
    const right = Math.max(...parts.map((p) => p.left + p.width));
    return {
      text: parts.map((p) => p.text.trim()).join(' '),
      left,
      top: Math.min(...parts.map((p) => p.top)),
      height: Math.max(...parts.map((p) => p.height)),
      width: right - left,
    };
  });
}

// OCR "]" isaretini sik sik "1" okur: acik "[" varken gelen ")" oncesindeki 1 aslinda "]".
function repairClosingBracket(line: string): string {
  const chars = line.split('');
  const stack: string[] = [];
  let quote = '';
  chars.forEach((ch, i) => {
    if (quote) {
      if (ch === quote && chars[i - 1] !== '\\') quote = '';
    } else if (ch === '"' || ch === "'") {
      quote = ch;
    } else if ('([{'.includes(ch)) {
      stack.push(ch);
    } else if (')]}'.includes(ch)) {
      if (ch === ')' && stack[stack.length - 1] === '[' && chars[i - 1] === '1') {
        chars[i - 1] = ']';
        stack.pop();
      }
      stack.pop();
    }
  });
  return chars.join('');
}

export function repairCode(code: string, lang: Lang = 'python'): string {
  if (lang !== 'python') {
    // Yalnizca dilden bagimsiz onarimlar: ad birlestirme, "a. b" -> "a.b", bosluklu cagri,
    // "[...1)" -> "[...])". Atama, ':' ve '/' duzeltmeleri Python'a ozgudur.
    return repairIdentifiers(code)
      .replace(/([A-Za-z0-9_)\]])(?: +\.|\. +)([A-Za-z_])/g, '$1.$2')
      .split('\n')
      .map((line) => repairClosingBracket(fixBracketSpacing(line, C_NOT_CALLABLE)))
      .join('\n');
  }
  // Bosluk duzeltmeleri once: "flattened. update" birlesmeden "=" onarimi yanlis yere girer.
  // Fonksiyon adinda bosluk olamaz: "def flatten dict(" -> "def flatten_dict("; sonraki ad
  // onarimi bu dogru adi sozluk olarak kullanir.
  const named = code.replace(/^(\s*def\s+)([A-Za-z_]\w*)\s+([A-Za-z_]\w*)\s*\(/gm, '$1$2_$3(');
  const spaced = repairIdentifiers(named)
    .replace(/'" *:/g, '":')
    .replace(/" +:/g, '":')
    .replace(/ \/([A-Za-z0-9_])/g, ' / $1')
    .replace(/([A-Za-z0-9_)\]])(?: +\.|\. +)([A-Za-z_])/g, '$1.$2')
    .replace(/ +:$/gm, ':');
  return spaced
    .split('\n')
    .map((line) => restoreAssignment(repairClosingBracket(fixBracketSpacing(line))))
    .join('\n');
}

const LINE_NUMBER = /^(\d{1,3})\s+(?=\S)/;
const ONLY_NUMBER = /^\d{1,3}$/;
const LINE_NUMBER_SHARE = 0.3;

// Editor satir numaralari kareye girdiyse ayiklanir; sol konum numara kadar saga kaydirilir ki
// girinti hesabi bozulmasin. Satirlarin bir kismi numarali degilse hic dokunulmaz.
function stripLineNumbers(lines: OcrLine[]): OcrLine[] {
  const numbered = lines.filter((l) => LINE_NUMBER.test(l.text.trim()) || ONLY_NUMBER.test(l.text.trim()));
  if (numbered.length < 2 || numbered.length < LINE_NUMBER_SHARE * lines.length) return lines;
  return lines.flatMap((line) => {
    const text = line.text.trim();
    if (ONLY_NUMBER.test(text)) return [];
    const match = text.match(LINE_NUMBER);
    if (!match) return [line];
    // Kod numaradan biraz daha sagda baslar; varsa ikinci kelimenin konumu kesin baslangictir.
    const shift = line.words && line.words.length > 1
      ? line.words[1].left - line.left
      : match[0].length * (line.width / text.length);
    return [{ ...line, text: text.slice(match[0].length), left: line.left + shift, width: line.width - shift, words: line.words?.slice(1) }];
  });
}

const STATEMENT_KEYWORDS = new Set(
  ('if elif else for while try except finally with def class return yield raise import from ' +
    'pass break continue del global nonlocal assert lambda print async await').split(' '),
);

// "flattened[new key]- value" ve "new_key f(...)" gibi satirlarda kaybolan "=" geri konur.
// Python'da ad ile basa gelen ve hemen bir ifadeyle devam eden satir zaten gecersizdir.
function restoreAssignment(line: string): string {
  if (/[=<>!]=|[^=!<>]=[^=]/.test(line)) return line;
  const target = /^(\s*)([A-Za-z_][A-Za-z0-9_.]*(?:\[[^\]]*\])?)(\s*-\s+|\s+)(?=[A-Za-z_"'(\[{0-9])/;
  const match = line.match(target);
  if (!match || STATEMENT_KEYWORDS.has(match[2])) return line;
  const rest = line.slice(match[0].length);
  if (/^(if|else|in|for|and|or|not|is|as)\b/.test(rest)) return line;
  return `${match[1]}${match[2]} = ${rest}`;
}

const PYTHON_WORDS = /\b(def|return|if|else|elif|for|in|while|import|from|class|try|except|with|as|not|and|or|None|True|False|self|len|range)\b/g;

const LANG_WORDS: Record<Lang, RegExp> = {
  python: PYTHON_WORDS,
  java: /\b(public|private|protected|static|void|int|return|if|else|for|while|new|class|String|boolean|final|this|null|true|false|try|catch|throw)\b/g,
  javascript: /\b(function|const|let|var|return|if|else|for|while|new|class|this|null|undefined|true|false|async|await|try|catch|throw)\b/g,
  cpp: /\b(int|void|return|if|else|for|while|const|auto|std|class|struct|new|delete|nullptr|true|false|bool|char|include|template|using)\b/g,
};

// Bir aday ne kadar secilen dile (varsayilan Python) benziyor: gecerli olmasi en onemlisi,
// sonra dengeli parantez, tanidik anahtar kelimeler ve ASCII disi karakter cezasi.
export function scoreCode(
  code: string,
  isValid: (code: string) => boolean,
  lang: Lang = 'python',
): number {
  let score = isValid(code) ? 1000 : 0;
  for (const line of code.split('\n')) {
    const opens = (line.match(/[([{]/g) ?? []).length;
    const closes = (line.match(/[)\]}]/g) ?? []).length;
    score -= Math.abs(opens - closes) * 5;
  }
  score += (code.match(LANG_WORDS[lang]) ?? []).length * 2;
  score -= (code.match(/[^\x00-\x7f]/g) ?? []).length * 3;
  return score + Math.min(code.length, 2000) / 1000;
}

export function pickBestCode(
  candidates: string[],
  isValid: (code: string) => boolean,
  lang: Lang = 'python',
): string {
  const usable = candidates.filter((c) => c.trim());
  if (usable.length === 0) return '';
  return usable.reduce((best, c) =>
    scoreCode(c, isValid, lang) > scoreCode(best, isValid, lang) ? c : best,
  );
}

// Kullaniciya gosterilecek supheli satirlar (1'den baslayan numaralar): dengesiz parantez,
// ASCII disi karakter, birbirine yapismis iki ad. Python disi dillerde "yapismis ad" ve "tek
// basina ad" kurallari uygulanmaz ("int x" gecerlidir); parantez dengesi tum kod uzerinden
// (yorumlar ve stringler disinda) bakilir.
export function suspiciousLines(code: string, lang: Lang = 'python'): number[] {
  if (lang !== 'python') {
    const flagged = new Set(unbalancedLines(code, lang));
    code.split('\n').forEach((line, i) => {
      // Karakter sabitleri ('"', '\'') cikarildiktan sonra tek sayida " kalan satir supheli.
      const quotes = (line.replace(/'(?:\\.|[^'\\])'/g, '').match(/"/g) ?? []).length % 2;
      if (quotes > 0 || /[^\x00-\x7f]/.test(line)) flagged.add(i + 1);
    });
    return [...flagged].sort((a, b) => a - b);
  }
  return code.split('\n').flatMap((line, i) => {
    if (!line.trim()) return [];
    const opens = (line.match(/[([{]/g) ?? []).length;
    const closes = (line.match(/[)\]}]/g) ?? []).length;
    const words = line.trim().match(/^([A-Za-z_][A-Za-z0-9_.]*) +([A-Za-z_"'(])/);
    const glued = words !== null && !STATEMENT_KEYWORDS.has(words[1]);
    const ends = line.trimEnd();
    const unfinishedOk = /[,([{\\]$/.test(ends) || /^\s*[)\]}]/.test(line);
    const quotes = ((line.match(/"/g) ?? []).length % 2) + ((line.match(/'/g) ?? []).length % 2);
    // Tek basina bir ad ("flattened") gecerli ama anlamsiz; OCR genelde "= {}" kismini kaybetmistir.
    const lonely = /^\s*[A-Za-z_]\w*\s*$/.test(line) && !STATEMENT_KEYWORDS.has(line.trim());
    if (opens !== closes && !unfinishedOk) return [i + 1];
    // ")>" (eksik "-"), '*"' (eksik "= ") gibi Python'da anlamsiz karakter cifti.
    const oddPair = /\)>|\*"|"\*/.test(line);
    return quotes > 0 || lonely || oddPair || /[^\x00-\x7f]/.test(line) || glued ? [i + 1] : [];
  });
}

// VS Code girinti kilavuz cizgisi kirpintiya girince satir basinda "|" okunur; Python satiri
// "|" ile baslayamaz.
const GUIDE_BAR = /^\s*[|│¦]\s*/;
// Suslu parantezli dillerde satir "||" ile baslayabilir (kosulun devami); o korunur.
const GUIDE_BAR_C = /^\s*[|│¦](?!\|)\s*/;
const ODD_INDENT_SHARE = 0.3;

// Python her zaman 4 bosluk. JS/C++ kodu sik sik 2 boslukla yazilir: girintili satirlarin
// yeterli kismi 2'nin tek katlarina (2, 6, 10...) dusuyorsa birim 2 alinir.
function indentUnit(columns: number[], lang: Lang): number {
  if (lang === 'python') return INDENT_UNIT;
  const indented = columns.filter((c) => c >= 1);
  if (indented.length === 0) return INDENT_UNIT;
  const odd = indented.filter((c) => Math.round(c / 2) % 2 === 1).length;
  return odd >= ODD_INDENT_SHARE * indented.length ? 2 : INDENT_UNIT;
}

export function layoutCode(rawLines: OcrLine[], lang: Lang = 'python'): string {
  const python = lang === 'python';
  const guideBar = python ? GUIDE_BAR : GUIDE_BAR_C;
  const cleaned = rawLines.map((l) => ({ ...l, text: l.text.replace(guideBar, '') }));
  const usable = stripLineNumbers(cleaned.filter((l) => l.text.trim().length > 0));
  if (usable.length === 0) return '';
  const charWidth = median(usable.map((l) => l.width / l.text.trim().length));
  const lineHeight = median(usable.map((l) => l.height));
  const ordered = mergeRows(usable, lineHeight);
  const leftEdge = Math.min(...ordered.map((l) => l.left));
  const unit = indentUnit(ordered.map((l) => (l.left - leftEdge) / charWidth), lang);

  const out: string[] = [];
  let previousTop = ordered[0].top;
  let previous = { indent: -1, opensBlock: false };
  for (const line of ordered) {
    if (out.length > 0 && line.top - previousTop > BLANK_LINE_GAP * lineHeight) out.push('');
    previousTop = line.top;
    const columns = (line.left - leftEdge) / charWidth;
    let indent = Math.round(columns / unit) * unit;
    const fixed = fixCharacters(line.text.trim());
    const text = python ? restoreColon(fixed) : fixed;
    // ":" ile biten satirin alti mutlaka iceride olmali. Kilavuz cizgisi kutuya girince satir
    // oldugundan solda olculuyor ("if ...:" ile govdesi ayni hizaya dusuyordu). Yalniz Python.
    if (previous.opensBlock && indent <= previous.indent) indent = previous.indent + INDENT_UNIT;
    out.push(' '.repeat(indent) + text);
    previous = {
      indent,
      opensBlock: python && /:\s*(#.*)?$/.test(text) && !text.startsWith('#'),
    };
  }
  return `${repairCode(out.join('\n'), lang)}\n`;
}
