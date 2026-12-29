// Our script before their app.js (widgets/ui/assistant.js), with a fake `TerminalModels` and page.
// Why: their `app.js` keeps the chosen assistant to itself, so the script works through the two
// calls it makes and the rows of its model menu; the fakes stand for those, the list's status and
// the welcome text of an empty chat.
import fs from 'node:fs';
import vm from 'node:vm';
import test from 'node:test';
import assert from 'node:assert/strict';

const code = fs.readFileSync(new URL('../../widgets/ui/assistant.js', import.meta.url), 'utf8');
const signedIn = (installed, authed) => async () => ({
  ok: true, json: async () => ({ meta: { claude: { installed, authed } } }),
});
const never = () => new Promise(() => {});

function load({ fetch = signedIn(true, true), models, page = true, status = 'live' } = {}) {
  const limits = [], warnings = [], asked = [], clicks = [];
  const lse = { status, welcome: true };
  const TerminalModels = models ?? {
    deepseek: 'deepseek-x',
    state: {},
    managed: (id) => id === 'deepseek-x',
    defaultManaged: () => 'deepseek-x',
    refreshCatalogue: async (force) => {
      asked.push(force);
      TerminalModels.state.catalogueStatus = lse.status;
      return true;
    },
  };
  let chosen = null, redraw = () => {};
  const added = [];
  const menu = {
    querySelector: (selector) => {
      if (selector === '[data-pick-id="claude"]') {
        return { click: () => { clicks.push('claude'); choose('claude'); } };
      }
      assert.equal(selector, '[aria-current][data-provider]');
      return chosen ? { dataset: { provider: chosen } } : null;
    },
  };
  const composer = { before: (node) => added.push(node) };
  const document = {
    getElementById: (id) => (page ? {
      'air-picker-menu': menu, 'air-composer': composer, 'air-welcome': lse.welcome ? {} : null,
    }[id] : null),
    createElement: () => ({ style: {}, setAttribute() {}, hidden: false, textContent: '' }),
  };
  class MutationObserver {
    constructor(fn) { redraw = fn; }
    observe() {}
  }
  vm.runInNewContext(code, {
    TerminalModels, document, MutationObserver,
    fetch: (url) => { assert.equal(url, '/api/ai/status'); return fetch(); },
    // The limit runs out at once here; the test reads which limit was asked for.
    setTimeout: (fn, ms) => { limits.push(ms); return setTimeout(fn, 5); },
    console: { warn: (...a) => warnings.push(a.join(' ')) },
  });
  const choose = (id) => { chosen = id; redraw(); };
  return { TerminalModels, choose, added, limits, warnings, asked, clicks, lse };
}

// What their `refreshManagedCatalogue` does.
async function firstChoice(TerminalModels) {
  await TerminalModels.refreshCatalogue(true);
  return TerminalModels.defaultManaged();
}

test('signed in to Claude, the first choice is claude', async () => {
  const { TerminalModels, asked } = load();
  assert.equal(await firstChoice(TerminalModels), 'claude');
  assert.deepEqual(asked, [true]);
});

test('signed out, not installed or unknown, their own choice stands', async () => {
  for (const [installed, authed] of [[true, false], [false, true], [true, null]]) {
    const { TerminalModels } = load({ fetch: signedIn(installed, authed) });
    assert.equal(await firstChoice(TerminalModels), 'deepseek-x');
  }
});

test('a status that fails leaves their choice', async () => {
  const { TerminalModels } = load({ fetch: async () => { throw new Error('engine away'); } });
  assert.equal(await firstChoice(TerminalModels), 'deepseek-x');
});

test('a status that never answers leaves their choice after 6 s', async () => {
  const { TerminalModels, limits } = load({ fetch: never });
  assert.equal(await firstChoice(TerminalModels), 'deepseek-x');
  assert.deepEqual(limits, [6000]);
});

test('list offline and signed in, claude is chosen once and a later choice of the owner stays', async () => {
  const { TerminalModels, choose, clicks, lse } = load({ status: 'offline' });
  choose('deepseek-x');
  assert.equal(await TerminalModels.refreshCatalogue(), true);
  assert.deepEqual(clicks, ['claude']);
  choose('deepseek-x');
  await TerminalModels.refreshCatalogue();
  assert.deepEqual(clicks, ['claude']);
  // The list comes back: their page now makes its own first choice, over the owner's.
  lse.status = 'live';
  assert.equal(await firstChoice(TerminalModels), 'deepseek-x');
});

test('list offline and signed out, nothing is clicked', async () => {
  const { TerminalModels, choose, clicks } = load({ status: 'offline', fetch: signedIn(true, false) });
  choose('deepseek-x');
  await TerminalModels.refreshCatalogue();
  assert.deepEqual(clicks, []);
});

test('list offline, a choice or a chat the owner already started stays', async () => {
  for (const [id, welcome] of [['codex', true], ['deepseek-x', false]]) {
    const { TerminalModels, choose, clicks, lse } = load({ status: 'offline' });
    choose(id);
    lse.welcome = welcome;
    await TerminalModels.refreshCatalogue();
    assert.deepEqual(clicks, []);
    // Back on an empty LSE chat by the owner's own hand.
    choose('deepseek-x');
    lse.welcome = true;
    await TerminalModels.refreshCatalogue();
    assert.deepEqual(clicks, []);
  }
});

test('a list that loaded first and is lost later clicks nothing', async () => {
  const { TerminalModels, choose, clicks, lse } = load();
  choose('deepseek-x');
  assert.equal(await firstChoice(TerminalModels), 'claude');
  assert.deepEqual(clicks, []);
  lse.status = 'offline';
  await TerminalModels.refreshCatalogue();
  assert.deepEqual(clicks, []);
});

test('an LSE model shows the warning above the message box; claude and codex do not', () => {
  const { choose, added } = load();
  assert.equal(added.length, 1);
  const [line] = added;
  assert.equal(line.hidden, true);
  choose('deepseek-x');
  assert.equal(line.hidden, false);
  assert.equal(line.textContent, "This assistant runs on LSE's servers. Its tests do not use " +
    "ALPHA's engine and are not recorded. Choose Claude for ALPHA research.");
  for (const id of ['claude', 'codex', 'ext-1']) {
    choose(id);
    assert.equal(line.hidden, true, id);
  }
});

test('a page it does not know gives one console warning and no error', () => {
  for (const broken of [{ models: null, page: false }, { page: false }]) {
    const { warnings } = load(broken);
    assert.equal(warnings.length, 1);
  }
});
