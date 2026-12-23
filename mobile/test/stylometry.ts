// @ts-nocheck
// Stil profili: TypeScript ozelliklerinin Python (src/tez/stylometry.py) ile ayni oldugunu olcer.
// Veri: uv run python scripts/17_stil_referans.py
// Calistirma (mobile/ altinda): node test/stylometry.ts
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';

import { STYLE_FEATURES, styleFeatures, styleProfile } from '../src/stylometry.ts';

const root = new URL('..', import.meta.url).pathname.replace(/^\/([A-Za-z]:)/, '$1');
const ref = JSON.parse(readFileSync(`${root}assets/stil/referans.json`, 'utf8'));
const rows = readFileSync(`${root}test/fixtures/stil.jsonl`, 'utf8')
  .split('\n')
  .filter((l) => l.trim())
  .map((l) => JSON.parse(l));

assert.deepEqual(ref.ozellikler.map((o) => o.ad), [...STYLE_FEATURES]);

let bad = 0;
for (const [i, rec] of rows.entries()) {
  const got = styleFeatures(rec.code);
  assert.deepEqual(Object.keys(got).sort(), Object.keys(rec.ozellik).sort());
  for (const k of STYLE_FEATURES) {
    if (Math.abs(got[k] - rec.ozellik[k]) > 1e-9) {
      bad += 1;
      if (bad <= 10) console.log(`FARK #${i} ${k}: ts=${got[k]} py=${rec.ozellik[k]}\n${rec.code}`);
    }
  }
  for (const s of styleProfile(rec.code, ref)) {
    if (s.yon !== rec.yon[s.ad]) {
      bad += 1;
      if (bad <= 10) console.log(`YON FARKI #${i} ${s.ad}: ts=${s.yon} py=${rec.yon[s.ad]}`);
    }
  }
}
assert.equal(bad, 0, `${bad} fark`);
console.log(`stil esitligi: ${rows.length} kod x ${STYLE_FEATURES.length} ozellik birebir ayni`);
