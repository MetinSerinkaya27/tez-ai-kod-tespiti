// @ts-nocheck
// Java/JavaScript/C++ temizliginin Python (src/tez/cok_dil.py normalize_c_benzeri) ile birebir
// ayni oldugunu olcer; gecersiz (None) ornekler dahil.
// Veri: uv run python scripts/19_cok_dil_veri.py --fixture
// Calistirma (mobile/ altinda): node test/normalizeMulti.ts
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { registerHooks } from 'node:module';

import { normalizeMulti, pyExpandTabs, pyRstrip, pySplitlinesCount } from '../src/normalizeMulti.ts';

// src icindeki uzantisiz goreli importlar ('./normalize') Metro icin yazildi; Node'da .ts eklenir.
registerHooks({
  resolve(spec, ctx, next) {
    try {
      return next(spec, ctx);
    } catch (e) {
      if (spec.startsWith('.') && !spec.endsWith('.ts')) return next(`${spec}.ts`, ctx);
      throw e;
    }
  },
});
const { prepareCodeFor } = await import('../src/language.ts');

const root = new URL('..', import.meta.url).pathname.replace(/^\/([A-Za-z]:)/, '$1');
const rows = readFileSync(`${root}test/fixtures/cok_dil.jsonl`, 'utf8')
  .split('\n')
  .filter((l) => l.trim())
  .map((l) => JSON.parse(l));

// Python davranisinin elle dogrulanmis kucuk ornekleri.
assert.equal(pyExpandTabs('a\tb'), 'a   b');
assert.equal(pyExpandTabs('abcd\te'), 'abcd    e');
assert.equal(pyExpandTabs('😀\tx'), '😀   x'); // Python kod noktasi sayar
assert.equal(pyRstrip('x \x1c\x85'), 'x');
assert.equal(pyRstrip('x\ufeff'), 'x\ufeff');
assert.equal(pySplitlinesCount('a\nb\n'), 2);
assert.equal(pySplitlinesCount('a\x0bb'), 2);
assert.equal(normalizeMulti('int f() {\n  return 1; // yorum\n}\n', 'cpp'), 'int f() {\n  return 1;\n}\n');
assert.equal(normalizeMulti('f(x;\n', 'java'), null);
assert.equal(normalizeMulti('// yalniz yorum\n', 'java'), null);
assert.equal(normalizeMulti('const r = /[/]+/g; // y\n', 'javascript'), 'const r = /[/]+/g;\n');
assert.throws(() => normalizeMulti('x', 'python'));

let bad = 0;
const counts = {};
for (const [i, rec] of rows.entries()) {
  const got = normalizeMulti(rec.code, rec.lang);
  const c = (counts[rec.lang] ??= { n: 0, ok: 0, none: 0 });
  c.n += 1;
  if (rec.beklenen === null) c.none += 1;
  if (got === rec.beklenen) {
    c.ok += 1;
  } else {
    bad += 1;
    if (bad <= 5) {
      console.log(`FARK #${i} (${rec.lang})`);
      console.log('ts:', JSON.stringify(got)?.slice(0, 400));
      console.log('py:', JSON.stringify(rec.beklenen)?.slice(0, 400));
    }
  }
}
for (const [lang, c] of Object.entries(counts)) {
  console.log(`${lang.padEnd(10)} ${c.ok}/${c.n} ayni (gecersiz: ${c.none})`);
}
assert.equal(bad, 0, `${bad} ornek Python ile farkli`);

// Dil farkindalikli giris: Python eski yola gider, digerleri normalizeMulti + satir siniri.
const java = 'public int topla(int a, int b) {\n    // topla\n    int s = a + b;\n    if (s > 0) {\n        return s;\n    }\n    return 0;\n}\n';
const hazir = prepareCodeFor('java', java);
assert.equal(hazir.ok, true);
assert.equal(hazir.code, normalizeMulti(java, 'java'));
assert.equal(prepareCodeFor('java', 'int f() {\n  return 1;\n}\n').ok, false); // 3 satir < 5
const dengesiz = prepareCodeFor('cpp', 'int f() {\n  if (x) {\n    y();\n  \n  return 1;\n}\n');
assert.equal(dengesiz.ok, false);
assert.match(dengesiz.error, /parantez/);
const uzun = `void f() {\n${'  x++;\n'.repeat(85)}}\n`;
const uzunSonuc = prepareCodeFor('cpp', uzun);
assert.equal(uzunSonuc.ok, true);
assert.equal(uzunSonuc.notes.length, 1);
assert.equal(prepareCodeFor('javascript', '   ').ok, false);
assert.equal(prepareCodeFor('python', 'def f(x):\n    return x\n').ok, true);
assert.equal(prepareCodeFor('python', 'int f() { return 1; }').ok, false);

console.log('normalizeMulti testleri gecti');
