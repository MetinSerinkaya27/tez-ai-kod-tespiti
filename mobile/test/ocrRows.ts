// @ts-nocheck
// ocrRows: ML Kit'in kacirdigi kisa parcalarin bosluk okumasiyla geri gelmesi.
// Calistirma (mobile/ altinda): node test/ocrRows.ts
import assert from 'node:assert/strict';

import { assembleRows, planRows, regionsOf } from '../src/ocrRows.ts';

// Her karakter 20 px, satir yuksekligi 40 px; kutular eksen hizali.
const CW = 20;
const box = (text, col, row) => {
  const left = 100 + col * CW;
  const top = 50 + row * 60;
  const width = text.length * CW;
  return {
    text, left, top, width, height: 40,
    corners: [[left, top], [left + width, top], [left + width, top + 40], [left, top + 40]],
    words: text.split(' ').map((t) => ({ text: t, left })),
  };
};
// Sahte okuyucu: bolgedeki gercek karakterleri (sayfa) konumlariyla dondurur.
function fakeRead(page, region) {
  const [tl, tr] = region.corners;
  const start = tl[0] - region.padLeft;
  const end = tr[0] + region.padRight;
  const row = Math.round((tl[1] - 50) / 60);
  const chars = [];
  [...(page[row] ?? '')].forEach((ch, i) => {
    const center = 100 + i * CW + CW / 2;
    if (center > start && center < end) chars.push({ ch, conf: 0.99, at: (center - start) / (end - start) });
  });
  return chars;
}
const run = (page, boxes) => {
  const plans = planRows(boxes);
  const reads = regionsOf(plans).map((r) => fakeRead(page, r));
  return assembleRows(plans, reads).map((l) => [l.text, Math.round((l.left - 100) / CW)]);
};

// "y    = h_init": ML Kit "y" harfini hic bulmadi; bosluktan okunur, satir y'nin yerinden baslar.
const page1 = ['vy = v_init', 'y    = h_init'];
assert.deepEqual(run(page1, [box('vy = v_init', 0, 0), box('= h_init', 5, 1)]), [
  ['vy = v_init', 0],
  ['y = h_init', 0],
]);

// "v_init =     0    # m": ortadaki tek rakam kutular arasi bosluktan gelir.
const page2 = ['x = 1', 'v_init =     0    # m'];
assert.deepEqual(run(page2, [box('x = 1', 0, 0), box('v_init =', 0, 1), box('# m', 18, 1)]), [
  ['x = 1', 0],
  ['v_init = 0 # m', 0],
]);

// Bolunmus satirda kutu paylari boslugun karakterlerini zaten okuduysa (egik foto2'de "=" ve
// '""' iki kez cikiyordu) bosluktan gelen kopya atilir.
const split = planRows([box('a = f(x,', 0, 0), box('"")', 11, 0)]);
assert.equal(split[0].parts.map((p) => p.kind).join(' '), 'box gap box');
const chars = (text) => [...text].map((ch, i) => ({ ch, conf: 0.99, at: (i + 0.5) / text.length }));
const inGap = (text) => [...text].map((ch, i) => ({ ch, conf: 0.99, at: 0.4 + i * 0.05 }));
assert.equal(assembleRows(split, [chars('a = f(x, "'), inGap(', "'), chars('"")')])[0].text, 'a = f(x, " "")');
assert.equal(assembleRows(split, [chars('a = f(x,'), inGap('"'), chars('"")')])[0].text, 'a = f(x, "")');
// Kopya degilse eklenir.
assert.equal(assembleRows(split, [chars('a = f(x,'), inGap('0'), chars('"")')])[0].text, 'a = f(x, 0 "")');

// Girintili satirda bos sol bolge bir sey eklemez, girinti korunur.
const page4 = ['if x:', '    return 1'];
assert.deepEqual(run(page4, [box('if x:', 0, 0), box('return 1', 4, 1)]), [
  ['if x:', 0],
  ['return 1', 4],
]);

// Satir numarasi sutunu: numara ayri satir olarak kalir (layoutCode ayiklar), "g" geri gelir.
const page5 = ['1  ### baslik', '2  g =   9.81'];
assert.deepEqual(run(page5, [box('1', 0, 0), box('### baslik', 3, 0), box('2', 0, 1), box('9.81', 9, 1)]), [
  ['### baslik', 3],
  ['1', 0],
  ['g = 9.81', 3],
  ['2', 0],
]);

console.log('ocrRows testleri gecti');
