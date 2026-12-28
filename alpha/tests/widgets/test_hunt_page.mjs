// The filter box on the page of the edge hunt (terminal/alpha_terminal/hunt/page.js), in a small
// stand-in for the page. Two words must leave the rows that hold both.
import fs from 'node:fs';
import vm from 'node:vm';
import test from 'node:test';
import assert from 'node:assert/strict';

const code = fs.readFileSync(new URL('../../terminal/alpha_terminal/hunt/page.js', import.meta.url), 'utf8');

function load(texts) {
  const heard = {};
  const box = { value: '', addEventListener: (kind, fn) => { heard[kind] = fn; } };
  const note = { textContent: '' };
  const rows = texts.map((textContent) => ({ textContent, hidden: false }));
  const document = {
    getElementById: (id) => ({ filter: box, note })[id],
    querySelectorAll: (what) => (what === '#ideas tbody tr' ? rows : []),
  };
  vm.runInNewContext(code, { document });
  const type = (text) => { box.value = text; heard.input(); };
  return { type, note, shown: () => rows.filter((r) => !r.hidden).map((r) => r.textContent) };
}
const TEXTS = ['12 Calm markets, 20 days', '13 Calm markets, 60 days', '14 Money traded, 20 days'];

test('two words leave the rows that hold both, in any order and any case', () => {
  const it = load(TEXTS);
  it.type('20 calm');
  assert.deepEqual(it.shown(), [TEXTS[0]]);
  assert.equal(it.note.textContent, '1 of 3 ideas');
  it.type('CALM');
  assert.deepEqual(it.shown(), TEXTS.slice(0, 2));
});

test('an empty box shows every row again', () => {
  const it = load(TEXTS);
  it.type('nothing like it');
  assert.deepEqual(it.shown(), []);
  it.type('  ');
  assert.deepEqual(it.shown(), TEXTS);
  assert.equal(it.note.textContent, '');
});
