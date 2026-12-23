// Dil farkindalikli giris: Python mevcut yoldan (normalize.ts prepareCode, bosluk
// kanonlastirmasi dahil) gecer; Java/JavaScript/C++ egitim verisindeki temizlikle
// (normalizeMulti, scripts/19_cok_dil_veri.py) hazirlanir. Tokenizer dilden bagimsizdir.
import { prepareCode, type PrepareResult } from './normalize';
import { normalizeMulti, pySplitlinesCount, yorumlariSil, type CLang } from './normalizeMulti';

export type Lang = 'python' | CLang;

export const LANGS: Lang[] = ['python', 'java', 'javascript', 'cpp'];

export const LANG_LABEL: Record<Lang, string> = {
  python: 'Python',
  java: 'Java',
  javascript: 'JavaScript',
  cpp: 'C++',
};

// Egitim verisi (19_cok_dil_veri.py MIN_SATIR, MAX_SATIR): temizlenmis kod 5..80 satir.
export const MIN_LINES = 5;
export const MAX_LINES = 80;

const NON_ASCII_NOTE =
  'Kodda İngilizce dışı karakterler var. Modeller İngilizce kodla eğitildiği için bu sonuç daha az güvenilir olabilir.';

/** Yapistirilan veya OCR'dan gelen metni secilen dile gore modele girecek hale getirir. */
export function prepareCodeFor(lang: Lang, input: string): PrepareResult {
  if (lang === 'python') return prepareCode(input);
  const ad = LANG_LABEL[lang];
  if (!input.trim()) {
    return { ok: false, error: `Lütfen analiz edilecek bir ${ad} kodu giriniz.` };
  }
  const code = normalizeMulti(input, lang);
  if (code === null) {
    const kalan = yorumlariSil(input.replace(/\r\n/g, '\n').replace(/\r/g, '\n'), lang);
    return {
      ok: false,
      error: kalan.trim()
        ? 'Parantezler dengeli değil: açılan ( [ { ile kapananlar eşleşmiyor. Eksik ya da fazla parantezleri ve kapanmamış tırnakları kontrol edin.'
        : 'Kodda yorum dışında bir şey bulunamadı.',
    };
  }
  const lines = pySplitlinesCount(code);
  if (lines < MIN_LINES) {
    return {
      ok: false,
      error: `Kod çok kısa (${lines} satır). Model ${ad} için yorumlar silindikten sonra ${MIN_LINES}–${MAX_LINES} satırlık kodlarla eğitildi; en az ${MIN_LINES} satırlık bir kod giriniz.`,
    };
  }
  const notes: string[] = [];
  if (lines > MAX_LINES) {
    notes.push(
      `Kod ${lines} satır. Model ${ad} için en fazla ${MAX_LINES} satırlık kodlarla eğitildi ve uzun kodun yalnızca başını ve sonunu görür; sonuç daha az güvenilir olabilir.`,
    );
  }
  if (!/[{;]/.test(code)) {
    notes.push(`Kodda hiç { ya da ; yok; ${ad} kodu gibi görünmüyor. Dil seçimini kontrol edin.`);
  }
  for (let k = 0; k < code.length; k += 1) {
    if (code.charCodeAt(k) > 127) {
      notes.push(NON_ASCII_NOTE);
      break;
    }
  }
  return { ok: true, code, notes };
}
