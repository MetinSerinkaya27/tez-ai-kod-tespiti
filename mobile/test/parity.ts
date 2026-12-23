// @ts-nocheck
// TypeScript kod temizleme ve tokenizer'in Python ile birebir ayni oldugunu olcer.
// Veri: uv run python scripts/14_mobil_model_hazirla.py --fixture
// Calistirma (mobile/ altinda): node test/parity.ts
import { createReadStream, readFileSync, writeFileSync } from 'node:fs';
import { createInterface } from 'node:readline';

import { prepareCode } from '../src/normalize.ts';
import { createTokenizer } from '../src/tokenizer.ts';

const root = new URL('..', import.meta.url).pathname.replace(/^\/([A-Za-z]:)/, '$1');
const data = JSON.parse(readFileSync(`${root}assets/model/tokenizer.json`, 'utf8'));
const config = JSON.parse(readFileSync(`${root}assets/model/config.json`, 'utf8'));
const tokenizer = createTokenizer(data, config);

const stats = new Map();
const mismatches = [];
const MAX_SAVED = 60;

function firstDiff(a, b) {
  let i = 0;
  while (i < a.length && i < b.length && a[i] === b[i]) i += 1;
  return i;
}

const rl = createInterface({
  input: createReadStream(`${root}test/fixtures/parity.jsonl`, 'utf8'),
  crlfDelay: Infinity,
});

for await (const line of rl) {
  if (!line.trim()) continue;
  const rec = JSON.parse(line);
  const s = stats.get(rec.kind) ?? { n: 0, norm: 0, notes: 0, tok: 0 };
  stats.set(rec.kind, s);
  s.n += 1;

  const got = prepareCode(rec.input);
  const code = got.ok ? got.code : null;
  if (code === rec.code) {
    s.norm += 1;
    if (got.notes.length === rec.notes) s.notes += 1;
  } else if (mismatches.length < MAX_SAVED) {
    const at = code === null ? -1 : firstDiff(code, rec.code);
    mismatches.push({
      kind: rec.kind, name: rec.name, at,
      error: got.ok ? undefined : got.error,
      got: code === null ? null : code.slice(Math.max(0, at - 60), at + 80),
      want: at < 0 ? rec.code.slice(0, 120) : rec.code.slice(Math.max(0, at - 60), at + 80),
    });
  }

  const ids = tokenizer.encode(rec.code);
  if (ids.length === rec.ids.length && ids.every((v, i) => v === rec.ids[i])) {
    s.tok += 1;
  } else if (mismatches.length < MAX_SAVED) {
    const at = firstDiff(ids, rec.ids);
    mismatches.push({
      kind: rec.kind, name: rec.name, tokenizer: true, at,
      got: ids.slice(Math.max(0, at - 3), at + 5),
      want: rec.ids.slice(Math.max(0, at - 3), at + 5),
    });
  }
}

let totals = { n: 0, norm: 0, notes: 0, tok: 0 };
for (const [kind, s] of stats) {
  for (const k of Object.keys(totals)) totals[k] += s[k];
  console.log(`${kind.padEnd(20)} n=${String(s.n).padStart(5)} `
    + `normalize=${(100 * s.norm / s.n).toFixed(2)}% uyari=${(100 * s.notes / s.n).toFixed(2)}% `
    + `tokenizer=${(100 * s.tok / s.n).toFixed(2)}%`);
}
console.log(`${'TOPLAM'.padEnd(20)} n=${String(totals.n).padStart(5)} `
  + `normalize=${(100 * totals.norm / totals.n).toFixed(2)}% (${totals.n - totals.norm} fark) `
  + `tokenizer=${(100 * totals.tok / totals.n).toFixed(2)}% (${totals.n - totals.tok} fark)`);
writeFileSync(`${root}test/fixtures/mismatch.json`, JSON.stringify(mismatches, null, 1));
