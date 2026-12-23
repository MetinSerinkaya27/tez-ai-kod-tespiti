// Python disi diller (Java, JavaScript, C++) icin kod temizligi: src/tez/cok_dil.py'deki
// normalize_c_benzeri'nin birebir karsiligi. Modelin gordugu metin egitimdekiyle ayni olmali;
// esitlik test/normalizeMulti.ts ile olculur (ornekler: scripts/19_cok_dil_veri.py --fixture).
//
// Python ile ayni sonuc icin dikkat edilenler:
// - Python dizinleri kod noktasi sayar; JS dizgileri UTF-16'dir. Bu yuzden metin once kod
//   noktasi dizisine cevrilir ve tum taramalar bu dizi uzerinde yapilir.
// - str.isalnum/isalpha Unicode farkindadir (\p{L}, \p{N} ile karsilanir).
// - str.strip/rstrip'in bosluk kumesi JS trim'inkinden farklidir (\x1c-\x1f ve \x85 dahil,
//   \ufeff haric); asagidaki PY_SPACE kullanilir.
// - str.expandtabs(4) sekme duraklarina gore acar (duz yer degistirme degil).

export type CLang = 'java' | 'javascript' | 'cpp';

// JS'de '/' bu karakterlerden (ya da metin basindan) sonra gelirse bolme degil duzenli ifadedir.
const REGEX_ONCESI = new Set('(,=:[!&|?{};+-*%<>~^'.split(''));
const REGEX_ONCESI_KELIME = new Set([
  'return', 'typeof', 'case', 'do', 'else', 'in', 'of', 'new', 'delete', 'void', 'throw',
]);

// Python str.isspace() == True olan karakterler.
const PY_SPACE = new Set([
  '\t', '\n', '\x0b', '\x0c', '\r', '\x1c', '\x1d', '\x1e', '\x1f', ' ', '\x85', '\xa0',
  '\u1680', '\u2000', '\u2001', '\u2002', '\u2003', '\u2004', '\u2005', '\u2006', '\u2007',
  '\u2008', '\u2009', '\u200a', '\u2028', '\u2029', '\u202f', '\u205f', '\u3000',
]);

const ALPHA = /^\p{L}$/u;
const ALNUM = /^[\p{L}\p{N}]$/u;

const isAlpha = (c: string) => ALPHA.test(c);
const isAlnum = (c: string) => ALNUM.test(c);

/** Python str.rstrip() */
export function pyRstrip(s: string): string {
  const cps = Array.from(s);
  let end = cps.length;
  while (end > 0 && PY_SPACE.has(cps[end - 1])) end -= 1;
  return cps.slice(0, end).join('');
}

/** Python str.strip() ile bos mu */
function pyBlank(s: string): boolean {
  for (const c of s) if (!PY_SPACE.has(c)) return false;
  return true;
}

/** Python str.expandtabs(4): sutun \n ve \r'de sifirlanir, her kod noktasi bir sutun. */
export function pyExpandTabs(s: string, size = 4): string {
  let out = '';
  let col = 0;
  for (const c of s) {
    if (c === '\t') {
      const n = size - (col % size);
      out += ' '.repeat(n);
      col += n;
    } else {
      out += c;
      col = c === '\n' || c === '\r' ? 0 : col + 1;
    }
  }
  return out;
}

const PY_LINE_BREAKS = new Set([
  '\n', '\r', '\x0b', '\x0c', '\x1c', '\x1d', '\x1e', '\x85', '\u2028', '\u2029',
]);

/** Python len(s.splitlines()): egitimdeki 5..80 satir siniri bu sayimla uygulanmisti. */
export function pySplitlinesCount(s: string): number {
  const cps = Array.from(s);
  let count = 0;
  let i = 0;
  while (i < cps.length) {
    // Bir satir: ayiraca kadar (ayirac dahil) ilerle.
    while (i < cps.length && !PY_LINE_BREAKS.has(cps[i])) i += 1;
    if (i < cps.length) {
      if (cps[i] === '\r' && cps[i + 1] === '\n') i += 1;
      i += 1;
    }
    count += 1;
  }
  return count;
}

function oncekiKelime(kod: string[], i: number): string {
  let j = i;
  while (j > 0 && (kod[j - 1] === ' ' || kod[j - 1] === '\t')) j -= 1;
  let k = j;
  while (k > 0 && (isAlnum(kod[k - 1]) || kod[k - 1] === '_' || kod[k - 1] === '$')) k -= 1;
  return kod.slice(k, j).join('');
}

function oncekiKarakter(kod: string[], i: number): string {
  let j = i - 1;
  while (j >= 0 && ' \t\r\n'.includes(kod[j])) j -= 1;
  return j >= 0 ? kod[j] : '';
}

/** kod[i] acilis tirnagi; kapanistan sonraki dizin (satir sonunda biten bozuk string satir
 * sonunda kapanmis sayilir; ` sablonlari satir atlayabilir). */
function stringSonu(kod: string[], i: number, tirnak: string): number {
  const n = kod.length;
  let j = i + 1;
  while (j < n) {
    const c = kod[j];
    if (c === '\\') {
      j += 2;
      continue;
    }
    if (c === tirnak) return j + 1;
    if (c === '\n' && tirnak !== '`') return j;
    j += 1;
  }
  return n;
}

function regexSonu(kod: string[], i: number): number {
  const n = kod.length;
  let j = i + 1;
  let sinif = false;
  while (j < n) {
    const c = kod[j];
    if (c === '\\') {
      j += 2;
      continue;
    }
    if (c === '\n') return j;
    if (sinif) {
      if (c === ']') sinif = false;
    } else if (c === '[') {
      sinif = true;
    } else if (c === '/') {
      j += 1;
      while (j < n && isAlpha(kod[j])) j += 1;
      return j;
    }
    j += 1;
  }
  return n;
}

function startsAt(kod: string[], i: number, s: string): boolean {
  for (let k = 0; k < s.length; k += 1) if (kod[i + k] !== s[k]) return false;
  return true;
}

/** Yorumlari siler; yorumun yerine (satir yapisi korunsun diye) yalnizca satir sonlari kalir. */
export function yorumlariSil(text: string, dil: CLang): string {
  const kod = Array.from(text);
  const tirnaklar = dil === 'javascript' ? '"\'`' : '"\'';
  const out: string[] = [];
  const n = kod.length;
  let i = 0;
  while (i < n) {
    const c = kod[i];
    if (tirnaklar.includes(c)) {
      const j = stringSonu(kod, i, c);
      out.push(kod.slice(i, j).join(''));
      i = j;
    } else if (startsAt(kod, i, '//')) {
      const j = kod.indexOf('\n', i);
      i = j < 0 ? n : j;
    } else if (startsAt(kod, i, '/*')) {
      let j = -1;
      for (let k = i + 2; k + 1 < n; k += 1) {
        if (kod[k] === '*' && kod[k + 1] === '/') {
          j = k;
          break;
        }
      }
      j = j < 0 ? n : j + 2;
      let satir = 0;
      for (let k = i; k < j; k += 1) if (kod[k] === '\n') satir += 1;
      out.push('\n'.repeat(satir));
      i = j;
    } else if (
      c === '/' &&
      dil === 'javascript' &&
      (REGEX_ONCESI.has(oncekiKarakter(kod, i)) ||
        oncekiKarakter(kod, i) === '' ||
        REGEX_ONCESI_KELIME.has(oncekiKelime(kod, i)))
    ) {
      const j = regexSonu(kod, i);
      out.push(kod.slice(i, j).join(''));
      i = j;
    } else {
      out.push(c);
      i += 1;
    }
  }
  return out.join('');
}

const ESLIK: Record<string, string> = { ')': '(', ']': '[', '}': '{' };

/** Yorumlari silinmis kodda ({[ parantezleri (string disinda) dengeli mi. */
function dengeli(text: string, dil: CLang): boolean {
  return dengesizSatirlar(text, dil).length === 0;
}

/** Dengesiz parantezlerin satirlari (1 tabanli): eslesmeyen kapanis ya da kapanmayan acilis.
 * Girdi yorumlari silinmis koddur; satir yapisi yorum silmede korundugu icin numaralar ham
 * metindekiyle aynidir. */
function dengesizSatirlar(text: string, dil: CLang): number[] {
  const kod = Array.from(text);
  const tirnaklar = dil === 'javascript' ? '"\'`' : '"\'';
  const yigin: { c: string; satir: number }[] = [];
  const n = kod.length;
  let satir = 1;
  let i = 0;
  while (i < n) {
    const c = kod[i];
    if (tirnaklar.includes(c)) {
      const j = stringSonu(kod, i, c);
      for (let k = i; k < j && k < n; k += 1) if (kod[k] === '\n') satir += 1;
      i = j;
      continue;
    }
    if (c === '\n') satir += 1;
    if ('([{'.includes(c)) {
      yigin.push({ c, satir });
    } else if (')]}'.includes(c)) {
      const ust = yigin.pop();
      if (!ust) return [satir];
      if (ust.c !== ESLIK[c]) return ust.satir === satir ? [satir] : [ust.satir, satir];
    }
    i += 1;
  }
  return yigin.map((y) => y.satir);
}

/** Kullaniciya gosterilecek dengesiz parantez satirlari (ham metne gore, 1 tabanli). */
export function unbalancedLines(code: string, dil: CLang): number[] {
  const kod = code.replace(/\r\n/g, '\n').replace(/\r/g, '\n');
  return [...new Set(dengesizSatirlar(yorumlariSil(kod, dil), dil))];
}

/** Java/JavaScript/C++ kodunu temizler; gecersizse null (Python'daki None). */
export function normalizeMulti(input: string, dil: CLang): string | null {
  if (dil !== 'java' && dil !== 'javascript' && dil !== 'cpp') {
    throw new Error(`desteklenmeyen dil: ${dil}`);
  }
  const kod = input.replace(/\r\n/g, '\n').replace(/\r/g, '\n');
  const temiz = yorumlariSil(kod, dil);
  const hamSatirlar = kod.split('\n');
  const yeniSatirlar = temiz.split('\n');
  let satirlar: string[] = [];
  const adet = Math.min(hamSatirlar.length, yeniSatirlar.length);
  for (let k = 0; k < adet; k += 1) {
    const yeni = pyRstrip(pyExpandTabs(yeniSatirlar[k], 4));
    // Yalnizca yorumdan olusan satir (ham satirda yazi vardi, temizlenince bos kaldi) atilir.
    if (!yeni && !pyBlank(hamSatirlar[k])) continue;
    satirlar.push(yeni);
  }
  while (satirlar.length && !satirlar[0]) satirlar.shift();
  while (satirlar.length && !satirlar[satirlar.length - 1]) satirlar.pop();
  if (!satirlar.length) return null;
  let girinti = Infinity;
  for (const s of satirlar) {
    if (!s) continue;
    let b = 0;
    while (s[b] === ' ') b += 1;
    girinti = Math.min(girinti, b);
  }
  // Ortak girinti yalnizca ASCII bosluk oldugu icin UTF-16 dilimleme kod noktasiyla aynidir.
  satirlar = satirlar.map((s) => s.slice(girinti));
  const sonuc = `${satirlar.join('\n')}\n`;
  if (!dengeli(sonuc, dil)) return null;
  return sonuc;
}
