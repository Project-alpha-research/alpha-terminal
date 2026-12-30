// Our script after their app.js (widgets/ui/after.js), with fakes for their functions.
// Why: it wraps functions that only their page has. The fakes are declared as theirs are (top-level
// functions and constants of a script), so a wrap that their own calls would not reach fails here.
import fs from 'node:fs';
import vm from 'node:vm';
import test from 'node:test';
import assert from 'node:assert/strict';

const read = (path) => fs.readFileSync(new URL(path, import.meta.url), 'utf8');
const code = read('../../widgets/ui/after.js');
const THEIRS = {
  pyTermReport: 'function pyTermReport(...args) { said("pyTermReport", ...args); (args[2] || pyTermConsole().term).write("theirs"); }',
  pyTermConsole: 'function pyTermConsole() { return { term: consoleTerm }; }',
  pyRun: 'function pyRun() { said("pyRun"); return "ran"; }',
  pyShowErr: 'function pyShowErr(text) { said("pyShowErr", text); }',
  setPricePollError: 'function setPricePollError(text) { const s = document.getElementById("status"); s.textContent = [s.textContent.split(" · ")[0], text].filter(Boolean).join(" · "); }',
  wsxRun: 'function wsxRun() { said("wsxRun"); return "ran"; }',
  wsxShowErr: 'function wsxShowErr(text) { said("wsxShowErr", text); const e = document.getElementById("wsx-err"); e.textContent = text; e.classList.remove("hidden"); }',
};
// Their constants of the top level.
const CONSTANTS = {
  py: 'const py = { open: "a.py" };',
  wsx: 'const wsx = { data: null, open: "a.py", bufs: { "a.py": { content: "x = 1" } }, closedDirs: {} };',
  state: 'const state = {};',
};

class Element {
  constructor(id = '', ...classes) {
    const names = new Set(classes);
    Object.assign(this, { id, children: [], attrs: {}, own: '', watcher: null, body: null });
    this.classList = {
      add: (name) => names.add(name), remove: (name) => names.delete(name), contains: (name) => names.has(name),
    };
  }
  set innerHTML(_) { throw new Error('innerHTML is not used'); }
  get textContent() { return this.own; }
  set textContent(text) { this.own = text; this.watcher?.(); }
  setAttribute(name, value) { this.attrs[name] = value; }
  append(node) { this.children.push(node); }
  querySelector(selector) { assert.equal(selector, '.dash-body'); return this.body; }
}

function load({ gone = [], dash = true, constants = {} } = {}) {
  const calls = [], warnings = [], heard = {}, timers = [], watchers = [];
  const clock = { now: 1_000_000 };
  const nodes = Object.fromEntries([new Element('status', 'hidden'), new Element('py-code'), new Element('dash'),
    new Element('wsx-err', 'hidden')].map((node) => [node.id, node]));
  nodes['py-code'].value = 'x = 1';
  nodes.dash.body = { scrollTop: 340 };
  const term = () => ({ out: [], write(text) { this.out.push(text); } });
  const consoleTerm = term();
  const listen = (kind, fn) => (heard[kind] ??= []).push(fn);
  const body = new Element(), head = new Element();
  const page = vm.createContext({
    consoleTerm,
    // Taken here and not in their script, or the lists would be of another realm and never equal.
    said: (...args) => calls.push(args),
    addEventListener: listen,
    document: { body, head, addEventListener: listen, createElement: () => new Element(), getElementById: (id) => nodes[id] ?? null },
    MutationObserver: class {
      constructor(fn) { this.fn = fn; this.records = []; watchers.push(this); }
      observe(node) { node.watcher = () => this.records.push({}); }
      takeRecords() { return this.records.splice(0); }
    },
    Date: { now: () => clock.now },
    setTimeout: (fn, ms) => timers.push({ fn, at: clock.now + ms }),
    clearTimeout: (id) => { if (id) timers[id - 1].fn = () => {}; },
    console: { warn: (...args) => warnings.push(args.join(' ')) },
  });
  page.window = page;
  const app = Object.entries(THEIRS).filter(([name]) => !gone.includes(name)).map(([, text]) => text);
  for (const [name, text] of Object.entries({ ...CONSTANTS, ...constants })) if (!gone.includes(name)) app.push(text);
  vm.runInContext(app.join('\n'), page);
  vm.runInContext(code, page);
  // Their dash.js comes after our script.
  page.redraw = () => { calls.push(['dashRender']); nodes.dash.body = { scrollTop: 0 }; };
  if (dash) vm.runInContext('function dashRender() { redraw(); }', page);
  // As in a browser: an observer hears of its changes after the task that made them.
  const tell = () => { for (const watcher of watchers) if (watcher.takeRecords().length) watcher.fn(); };
  const send = (kind) => { tell(); for (const fn of heard[kind] ?? []) fn({}); };
  send('DOMContentLoaded');
  const wait = (ms) => {
    tell();
    clock.now += ms;
    for (const timer of timers) if (timer.at <= clock.now) { timer.fn(); timer.fn = () => {}; }
  };
  // As their own code calls it: by name, not through our object.
  const run = (text) => vm.runInContext(text, page);
  return { page, calls, warnings, nodes, term, consoleTerm, send, wait, run, line: () => { tell(); return body.children[0]; } };
}

const FLAGGED = 'This rule may use future prices: 8 of 8 checks changed when later bars were changed. ' +
  'A stop or limit order inside the bar can also cause this. ' +
  'Do not trust these figures before the script is checked.';
const COSTS = 'Costs: 0.10% a side, the default.';
const RUN_25 = 'Recorded as run 25. Ask the assistant what its figures mean.';
const answer = (...lines) => ({
  stats: { sharpeRatio: 9.1, alphaRunId: 25 },
  alpha: { alphaRunLines: lines.map(([text, warn = false]) => ({ text, warn })) },
});

test('a whole page starts with no warning', () => {
  assert.deepEqual(load().warnings, []);
});

test('the report of theirs comes first with the same arguments, then our lines in the same terminal', () => {
  const it = load();
  const own = it.term();
  Object.assign(it.page, { res: answer([FLAGGED, true], [COSTS], [RUN_25]), own });
  it.run('pyTermReport(res, 1200, own)');
  assert.equal(it.calls.length, 1);
  assert.deepEqual(it.calls[0].slice(1), [it.page.res, 1200, own]);
  assert.deepEqual(own.out, ['theirs', `  \x1b[97;41m${FLAGGED}\x1b[0m\r\n`, `  ${COSTS}\r\n`, `  ${RUN_25}\r\n`]);
  assert.deepEqual(it.consoleTerm.out, []);
});

test('a report without a terminal goes to the console of RUN, and only a warning has colours', () => {
  for (const lines of [
    [[COSTS], [RUN_25]],
    [['Not checked for future prices.'], [COSTS], [RUN_25]],
    [['Costs are off: not after costs.'], [RUN_25]],
    [[COSTS], ['Not recorded.', true]],
  ]) {
    const it = load();
    it.page.res = answer(...lines);
    it.run('pyTermReport(res, 1200)');
    assert.deepEqual(it.consoleTerm.out, ['theirs',
      ...lines.map(([text, warn]) => (warn ? `  \x1b[97;41m${text}\x1b[0m\r\n` : `  ${text}\r\n`))]);
  }
});

test('an answer of another engine gets one sentence and nothing else of ours', () => {
  for (const res of [{ stats: { sharpeRatio: 1 } }, {}]) {
    const it = load();
    it.page.res = res;
    it.run('pyTermReport(res, 1200)');
    assert.deepEqual(it.consoleTerm.out, ['theirs', "  This run did not use ALPHA's engine.\r\n"]);
  }
});

test('RUN in Algo Development: an empty or blank script gets a sentence, one with text runs', () => {
  const it = load();
  for (const text of ['', ' \n\t\n']) {
    it.nodes['py-code'].value = text;
    it.run('pyRun()');
  }
  assert.deepEqual(it.calls, [['pyShowErr', 'The script is empty.'], ['pyShowErr', 'The script is empty.']]);
  it.nodes['py-code'].value = 'trades = []';
  assert.equal(it.run('pyRun()'), 'ran');
  assert.deepEqual(it.calls.slice(2), [['pyRun']]);
});

test('RUN in Algo Development: a page to read gets a sentence and is not run', () => {
  const it = load({ constants: { py: 'const py = { open: "alpha-library/a.md" };' } });
  for (const text of ['# 52-week high', '']) {
    it.nodes['py-code'].value = text;
    it.run('pyRun()');
  }
  const said = ['pyShowErr', 'This is a page to read, not a script. Open a .py file, then press RUN.'];
  assert.deepEqual(it.calls, [said, said]);
});

test('RUN in Algo Development: with no open file theirs answers', () => {
  const it = load({ constants: { py: 'const py = { open: null };' } });
  assert.equal(it.run('pyRun()'), 'ran');
  assert.deepEqual(it.calls, [['pyRun']]);
});

test('RUN in the IDE: an empty or blank script gets a sentence, which goes when a script runs', () => {
  const it = load();
  for (const text of ['""', '" \\n"']) it.run(`wsx.bufs["a.py"].content = ${text}; wsxRun()`);
  assert.deepEqual(it.calls, [['wsxShowErr', 'The script is empty.'], ['wsxShowErr', 'The script is empty.']]);
  assert.equal(it.nodes['wsx-err'].classList.contains('hidden'), false);
  assert.equal(it.run('wsx.bufs["a.py"].content = "trades = []"; wsxRun()'), 'ran');
  assert.deepEqual(it.calls.slice(2), [['wsxRun']]);
  assert.equal(it.nodes['wsx-err'].classList.contains('hidden'), true);
});

test('RUN in the IDE: an error of theirs is not taken away', () => {
  const it = load();
  it.run('wsxShowErr("Import a price file first"); wsxRun()');
  assert.equal(it.nodes['wsx-err'].classList.contains('hidden'), false);
});

test('RUN in the IDE: a data tab, no file and a file that is not Python keep their own answer', () => {
  for (const state of ['wsx.data = "SPY"', 'wsx.open = null', 'wsx.open = "a.md"; wsx.bufs["a.md"] = { content: "" }']) {
    const it = load();
    it.run(`wsx.bufs["a.py"].content = ""; ${state}; wsxRun()`);
    assert.deepEqual(it.calls, [['wsxRun']], state);
  }
});

test('a change of theme draws the Dashboard again once, at the same place', () => {
  const it = load();
  it.send('theme-change');
  assert.deepEqual(it.calls, [['dashRender']]);
  assert.equal(it.nodes.dash.body.scrollTop, 340);
});

test('a change of theme draws nothing while the Dashboard is hidden, loading or has an editor open', () => {
  for (const change of [
    (nodes) => nodes.dash.classList.add('hidden'),
    (nodes) => { nodes.dash.body = null; },
    (nodes) => { nodes['dash-editor'] = new Element('dash-editor'); },
  ]) {
    const it = load();
    change(it.nodes);
    it.send('theme-change');
    assert.deepEqual(it.calls, []);
  }
});

const TABLE = 'in a strategy: use alpha_trend then alpha_trend.close';

test('their hidden answer to a click or a key stands at the bottom for 8 seconds', () => {
  for (const kind of ['click', 'keydown']) {
    const it = load();
    assert.equal(it.line().attrs.role, 'status');
    it.send(kind);
    it.wait(9000);
    it.nodes.status.textContent = TABLE;
    assert.equal(it.line().textContent, TABLE);
    it.wait(7900);
    assert.equal(it.line().textContent, TABLE);
    it.wait(200);
    assert.equal(it.line().textContent, '');
  }
});

test('a second answer has its own 8 seconds, also when it is the same text', () => {
  const it = load();
  for (let i = 0; i < 2; i += 1) {
    it.send('click');
    it.nodes.status.textContent = TABLE;
    it.wait(5000);
  }
  assert.equal(it.line().textContent, TABLE);
  it.wait(3100);
  assert.equal(it.line().textContent, '');
});

test('no answer is shown without a click, after an old click, or while their own line is visible', () => {
  const silent = load();
  silent.nodes.status.textContent = TABLE;
  const old = load();
  old.send('click');
  old.wait(10100);
  old.nodes.status.textContent = TABLE;
  const visible = load();
  visible.nodes.status.classList.remove('hidden');
  visible.send('click');
  visible.nodes.status.textContent = TABLE;
  for (const it of [silent, old, visible]) assert.equal(it.line().textContent, '');
});

test('a text that their price poll writes is no answer to a click', () => {
  // At once, or some time later; alone, or with their message on prices behind it.
  for (const pause of [0, 3000]) {
    for (const more of ['', 'Watchlist prices unavailable; retrying']) {
      const it = load();
      it.send('click');
      it.nodes.status.textContent = TABLE;
      assert.equal(it.line().textContent, TABLE);
      it.wait(9000);
      assert.equal(it.line().textContent, '');
      it.send('click');
      it.wait(pause);
      it.run(`setPricePollError(${JSON.stringify(more)})`);
      assert.equal(it.nodes.status.textContent, more ? `${TABLE} · ${more}` : TABLE);
      assert.equal(it.line().textContent, '', `${pause} ${more}`);
    }
  }
});

test('a new answer in the same moment as their price poll is shown', () => {
  const it = load();
  it.send('click');
  it.nodes.status.textContent = TABLE;
  it.run('setPricePollError("Watchlist prices unavailable; retrying")');
  assert.equal(it.line().textContent, TABLE);
});

test('the same table clicked twice shows its answer twice, for 8 seconds each', () => {
  const it = load();
  for (let i = 0; i < 2; i += 1) {
    it.send('click');
    it.wait(1000); // longer than a moment: the answer to a click can take its time
    it.nodes.status.textContent = TABLE;
    assert.equal(it.line().textContent, TABLE);
    it.wait(7900);
    assert.equal(it.line().textContent, TABLE);
    it.wait(200);
    assert.equal(it.line().textContent, '');
  }
});

test('the texts of a chart that loads are never shown', () => {
  const it = load();
  for (const text of ['loading EUR/USD…', 'error: candles failed: 502']) {
    it.send('click');
    it.nodes.status.textContent = text;
    assert.equal(it.line().textContent, '', text);
  }
});

test('a function of theirs that is gone stops one part and is named in one warning', () => {
  const works = {
    pyRun: (it) => { it.nodes['py-code'].value = ''; it.run('pyRun()'); return it.calls.at(-1)[0] === 'pyShowErr'; },
    colours: (it) => { it.page.res = answer([FLAGGED, true]); it.run('pyTermReport(res, 1200)'); return it.consoleTerm.out.at(-1).includes(FLAGGED); },
    wsxRun: (it) => { it.run('wsx.bufs["a.py"].content = ""; wsxRun()'); return it.calls.at(-1)[0] === 'wsxShowErr'; },
    answers: (it) => { it.send('click'); it.nodes.status.textContent = TABLE; return it.line().textContent === TABLE; },
    dashRender: (it) => { it.send('theme-change'); return it.calls.at(-1)[0] === 'dashRender'; },
  };
  for (const name of [...Object.keys(THEIRS), ...Object.keys(CONSTANTS)]) {
    const it = load({ gone: [name] });
    assert.equal(it.warnings.length, 1, name);
    assert.ok(it.warnings[0].includes(name), it.warnings[0]);
    if (!['pyRun', 'pyShowErr', 'py'].includes(name)) assert.ok(works.pyRun(it), name);
    if (!['pyTermReport', 'pyTermConsole'].includes(name)) assert.ok(works.colours(it), name);
    if (!['wsxRun', 'wsxShowErr', 'wsx'].includes(name)) assert.ok(works.wsxRun(it), name);
    if (name !== 'setPricePollError') assert.ok(works.answers(it), name);
    assert.ok(works.dashRender(it), name);
  }
  const it = load({ dash: false });
  assert.equal(it.warnings.length, 1);
  assert.ok(it.warnings[0].includes('dashRender'));
  assert.ok(works.pyRun(it));
});

test('their files still hold the functions as top-level functions, and dash.js comes after app.js', () => {
  const folder = '../../../lse_terminal/ui/static/';
  const app = read(`${folder}app.js`);
  for (const name of Object.keys(THEIRS)) assert.match(app, new RegExp(`^function ${name}\\(`, 'm'));
  for (const name of Object.keys(CONSTANTS)) assert.match(app, new RegExp(`^const ${name} = \\{`, 'm'));
  for (const name of ['closedDirs', 'dataTreeOpen']) assert.ok(app.includes(name), name);
  assert.match(read(`${folder}dash/dash.js`), /^function dashRender\(/m);
  const page = read(`${folder}index.html`);
  assert.ok(page.includes('id="manual-backtest"'));
  assert.ok(read('../../../frontend/src/lib/contractSpecs.ts').includes('lotSize: 100000'));
  assert.ok(page.indexOf('src="./app.js"') < page.indexOf('src="./dash/dash.js"'));
});

// As plain text: the objects are of the page's realm, so they are never equal to ours.
const folders = (it) => JSON.parse(it.run('JSON.stringify([wsx.closedDirs, state.dataTreeOpen])'));

test('the folders of ALPHA start closed, and what is already set stays', () => {
  assert.deepEqual(folders(load()), [{ 'alpha-library': true }, { 'ALPHA Home': false }]);
  for (const [before, after] of [
    ['{ Mine: false }', { 'ALPHA Home': false, Mine: false }],
    ['{ "ALPHA Home": true }', { 'ALPHA Home': true }],
  ]) {
    const it = load({ constants: { state: `const state = { dataTreeOpen: ${before} };` } });
    assert.deepEqual(folders(it), [{ 'alpha-library': true }, after]);
  }
});

test('without their list of closed folders one part stops and is named', () => {
  const gone = [
    load({ gone: ['state'] }),
    load({ constants: { wsx: CONSTANTS.wsx.replace(', closedDirs: {}', '') } }),
  ];
  for (const it of gone) {
    assert.equal(it.warnings.length, 1);
    assert.ok(it.warnings[0].includes('closedFolders'), it.warnings[0]);
    it.run('wsx.bufs["a.py"].content = ""; wsxRun(); pyRun()');
    assert.deepEqual(it.calls.map(([name]) => name), ['wsxShowErr', 'pyRun']);
    it.send('click');
    it.nodes.status.textContent = TABLE;
    assert.equal(it.line().textContent, TABLE);
  }
});

test('the folders have the names that our Python writes', () => {
  const python = '../../terminal/alpha_terminal/';
  assert.match(read(`${python}markets/tables.py`), /^TABLE_FOLDER = "ALPHA Home"$/m);
  assert.match(read(`${python}ideas/workspace_pages.py`), /else "alpha-library"$/m);
});

test('the Manual page says what a lot is, above the page and by style only', () => {
  const style = load().page.document.head.children.map((node) => node.textContent).join('\n');
  const line = style.match(/#manual-backtest::before \{\s*content: "([^"]+)"/)[1];
  assert.equal(line, 'Size: 1 lot is 1 share of a US stock or fund that this page knows. With another file name ' +
    'it can be 100,000 shares, and 0.01 lot is then 1,000 shares. Orders fill at their own price, also when ' +
    'the market jumps over it, so results can look better than real trading.');
  assert.ok(style.includes('#manual-backtest > :first-child {'));
  assert.ok(!style.includes('#manual-backtest > *'));
});
