// The script of the eye test's page (setup_lab/eye_page.html), in a small stand-in for a browser.
// Why: one pick must be one stored answer, and a pick that was not stored must never look stored.
import fs from 'node:fs';
import vm from 'node:vm';
import test from 'node:test';
import assert from 'node:assert/strict';

const html = fs.readFileSync(
  new URL('../../terminal/alpha_terminal/setup_lab/eye_page.html', import.meta.url), 'utf8');
const code = html.match(/<script>\n([\s\S]*?)<\/script>/)[1];
const PAIRS = [3, 4].map((n) => ({ n, left: `<svg>left ${n}</svg>`, right: `<svg>right ${n}</svg>` }));
const settle = () => new Promise((done) => setImmediate(done));

// `replies` are the answers of the server in order; the last one is used again.
function open(pairs, replies = [{ ok: true }]) {
  const nodes = {}, keys = [], sent = [];
  for (const [, id] of html.matchAll(/ id="([\w-]+)"/g)) {
    nodes[id] = { textContent: '', on: [], addEventListener(kind, fn) { this.on.push(fn); } };
  }
  nodes.test.textContent = JSON.stringify({ of: 40, pairs });
  vm.runInNewContext(code, {
    document: { getElementById: (id) => nodes[id], addEventListener: (kind, fn) => keys.push(fn) },
    location: { pathname: '/api/alpha/eye-test/0a1b2c3d' },
    fetch: async (url, options) => {
      sent.push([url, options.method, JSON.parse(options.body)]);
      const reply = replies[Math.min(sent.length, replies.length) - 1];
      if (reply instanceof Error) throw reply;
      return reply;
    },
  });
  return {
    nodes, sent,
    click: (side, detail = 1) => nodes[side].on.forEach((fn) => fn({ detail })),
    key: (key, more = {}) => keys.forEach((fn) => fn({ key, preventDefault() {}, ...more })),
  };
}

test('a click sends one answer and the next pair follows', async () => {
  const page = open(PAIRS);
  assert.equal(page.nodes.ask.textContent, 'Pair 3 of 40. Which chart would you rather trade?');
  assert.ok(decodeURIComponent(page.nodes['left-chart'].src).endsWith('<svg>left 3</svg>'));
  assert.ok(decodeURIComponent(page.nodes['right-chart'].src).endsWith('<svg>right 3</svg>'));
  page.click('left');
  page.click('right'); // before the first answer is stored
  await settle();
  page.click('left', 2); // the second half of a double click
  await settle();
  assert.deepEqual(page.sent, [['/api/alpha/eye-test/0a1b2c3d/answer', 'POST', { pair: 3, side: 'L' }]]);
  assert.equal(page.nodes.ask.textContent, 'Pair 4 of 40. Which chart would you rather trade?');
  assert.ok(decodeURIComponent(page.nodes['left-chart'].src).endsWith('<svg>left 4</svg>'));
});

test('the arrow keys pick too, and after the last pair the page says done', async () => {
  const page = open(PAIRS);
  page.key('ArrowRight');
  await settle();
  page.key('ArrowLeft', { repeat: true });
  page.key('ArrowLeft', { altKey: true });
  page.key('a');
  await settle();
  assert.equal(page.sent.length, 1);
  assert.equal(page.nodes.how.hidden, false);
  page.key('ArrowLeft');
  await settle();
  assert.deepEqual(page.sent.map((s) => s[2]), [{ pair: 3, side: 'R' }, { pair: 4, side: 'L' }]);
  assert.equal(page.nodes.ask.textContent, 'Done. Ask the assistant for your score.');
  assert.equal(page.nodes.charts.hidden, true);
  assert.equal(page.nodes.how.hidden, true);
  page.key('ArrowLeft');
  await settle();
  assert.equal(page.sent.length, 2);
});

for (const [why, reply] of [['refused', { ok: false, status: 500 }], ['lost', new Error('offline')]]) {
  test(`a ${why} send says "Not saved" and stays on the pair`, async () => {
    const page = open(PAIRS, [reply, { ok: true }]);
    page.click('right');
    await settle();
    assert.equal(page.nodes.said.textContent, 'Not saved. Try again.');
    assert.equal(page.nodes.ask.textContent, 'Pair 3 of 40. Which chart would you rather trade?');
    page.click('right');
    await settle();
    assert.equal(page.nodes.said.textContent, '');
    assert.equal(page.nodes.ask.textContent, 'Pair 4 of 40. Which chart would you rather trade?');
    assert.deepEqual(page.sent.map((s) => s[2]), [{ pair: 3, side: 'R' }, { pair: 3, side: 'R' }]);
  });
}

test('after the score has ended the test, the page is done and sends no more', async () => {
  const page = open(PAIRS, [{ ok: false, status: 410 }]);
  page.click('left');
  await settle();
  assert.equal(page.nodes.ask.textContent, 'Done. Ask the assistant for your score.');
  assert.equal(page.nodes.said.textContent, '');
  page.click('left');
  await settle();
  assert.equal(page.sent.length, 1);
});
