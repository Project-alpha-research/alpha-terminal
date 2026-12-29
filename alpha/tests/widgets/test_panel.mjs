// The ALPHA panel and the start buttons (widgets/ui/ui.js), in a small stand-in for their page.
// Why: the panel must only ever fill the message box, never send, and must show what the list says
// as text. The stand-in has no `innerHTML`, so a use of it fails the test.
import fs from 'node:fs';
import vm from 'node:vm';
import test from 'node:test';
import assert from 'node:assert/strict';

const code = fs.readFileSync(new URL('../../widgets/ui/ui.js', import.meta.url), 'utf8');
const NOW = Date.parse('2026-12-27T01:05:00Z');
const TOOLS = [
  { id: 'a', group: 'Test it', name: 'Backtest', what: 'Tests a rule.', prompt: 'Backtest SPY.', call: 'm:f' },
  { id: 'b', group: 'Test it', name: '<img src=x onerror=alert(1)>', what: 'Looks odd.', prompt: 'Try <b>this</b>.', call: 'm:g' },
  { id: 'c', group: 'Follow it', name: 'Notebooks', what: 'Opens a page.', prompt: '', call: 'page:workspace/sub-ws-notebooks' },
  { id: 'd', group: 'System', name: 'Research rules', what: 'Writes the rules.', prompt: 'Write the rules.', call: 'm:h' },
];
const STATUS = {
  written: '2026-12-27T01:00:00Z',
  jobs: { terminal: 'running', scan: 'waiting', update: 'waiting', line: 'running', hunt: 'waiting' },
  last_scan_day: '2026-12-26', last_backup: '2026-12-26T14:00:00Z', free_disk_gb: 20,
  version: '6f98c8f', version_taken_in: '6f98c8f',
};

class Node {
  constructor(tag, page) {
    Object.assign(this, { tag, page, children: [], parent: null, on: {}, attrs: {}, style: {}, dataset: {} });
    Object.assign(this, { hidden: false, open: false, disabled: false, value: '', id: '', className: '', own: '' });
    this.classList = {
      contains: (name) => this.className.split(' ').includes(name),
    };
  }
  set innerHTML(_) { throw new Error('innerHTML is not used'); }
  set textContent(text) { this.children = []; this.own = String(text); }
  get textContent() { return this.own + this.children.map((c) => c.textContent).join(''); }
  setAttribute(name, value) { this.attrs[name] = value; }
  append(...nodes) { for (const n of nodes) { n.parent = this; this.children.push(n); } }
  replaceChildren(...nodes) { this.children = []; this.append(...nodes); this.page.changed(this); }
  before(node) { this.beside(node, 0); }
  after(node) { this.beside(node, 1); }
  beside(node, step) {
    node.parent = this.parent;
    this.parent.children.splice(this.parent.children.indexOf(this) + step, 0, node);
  }
  addEventListener(kind, fn) { (this.on[kind] ??= []).push(fn); }
  dispatchEvent(event) {
    event.target ??= this;
    for (let n = this; n && !event.stopped; n = n.parent) for (const fn of n.on[event.type] ?? []) fn(event);
  }
  click() { if (!this.disabled) this.dispatchEvent(new Event('click')); }
  focus() { this.page.focused = this; }
  showModal() { this.open = true; }
  close() { this.open = false; }
  all() { return [this, ...this.children.flatMap((c) => c.all())]; }
}
class Event {
  constructor(type, more = {}) { Object.assign(this, { type, stopped: false }, more); }
  preventDefault() { this.prevented = true; }
  stopPropagation() { this.stopped = true; }
}

function load({ tools = TOOLS, status = STATUS, run = [200, { started: 'scan' }],
  contact = [200, { sec_contact: false }], viewOpen = () => true } = {}) {
  const page = { focused: null, head: null, watched: [], changed(node) { for (const w of this.watched) if (w.node === node) w.fn(); } };
  const make = (tag, id = '', className = '') => Object.assign(new Node(tag, page), { id, className });
  const body = make('body'), head = page.head = make('head'), bar = make('div', 'topline');
  bar.append(make('div', 'terminal-theme'));
  const rail = make('aside', 'ai-rail'), chat = make('div', 'air-chat'), msgs = make('div', 'air-msgs');
  const composer = make('div', 'air-composer'), input = make('textarea', 'air-input');
  const send = make('button', 'air-send');
  composer.append(input, send, make('div', 'air-picker-menu'));
  chat.append(msgs, composer);
  rail.append(chat, make('button', 'air-expand'), make('button', 'air-mode-chat'));
  body.append(bar, rail);
  const find = (id) => body.all().find((n) => n.id === id) ?? null;
  const document = { body, head, getElementById: find, createElement: (tag) => make(tag) };
  const requests = [], views = [], sent = [], heard = [], tabs = [];
  send.addEventListener('click', () => sent.push(input.value));
  input.addEventListener('keydown', () => sent.push(input.value));
  input.addEventListener('input', () => heard.push(input.value));
  const answers = {
    '/api/ai/status': [200, { meta: { claude: { installed: true, authed: true } } }],
    '/api/alpha/tools': [200, tools],
    '/api/alpha/system': status === null ? [404, { detail: 'System status is not set up here.' }] : [200, status],
    '/api/alpha/system/run': run,
    '/api/alpha/owner-settings': contact,
  };
  const warnings = [], waits = [];
  vm.runInNewContext(code, {
    document, Event, console: { warn: (...a) => warnings.push(a.join(' ')) },
    // The wait of 3 seconds ends when a test says so.
    setTimeout: (fn, ms, ...more) => (ms === 3000 ? waits.push(fn) : setTimeout(fn, ms, ...more)),
    TerminalModels: { managed: () => false, defaultManaged: () => 'x', refreshCatalogue: async () => true },
    MutationObserver: class {
      constructor(fn) { this.fn = fn; }
      observe(node) { page.watched.push({ node, fn: this.fn }); }
    },
    Date: class extends Date { static now() { return NOW; } },
    window: { open: (...how) => { tabs.push(how); return null; } },
    viewOpen: (view) => { views.push(view); return viewOpen(view); },
    fetch: async (url, options) => {
      if (url !== '/api/ai/status') requests.push([url, options?.body]);
      if (answers[url] === undefined) throw new Error('away');
      const [code, answer] = answers[url];
      return { ok: code === 200, status: code, json: async () => answer };
    },
  });
  const buttons = (text) => body.all().filter((n) => n.tag === 'button' && n.textContent.includes(text));
  const shown = (node) => { for (let n = node; n; n = n.parent) if (n.hidden) return false; return true; };
  const welcome = (on) => msgs.replaceChildren(make('div', on ? 'air-welcome' : ''));
  return { page, make, find, answers, input, rail, chat, requests, views, tabs, sent, heard, warnings, waits, buttons, shown, welcome,
    panel: () => find('alpha-panel') };
}
const settle = () => new Promise((done) => setTimeout(done, 5));
async function opened(options) {
  const it = load(options);
  assert.deepEqual(it.warnings, []);
  it.find('alpha-open').click();
  await settle();
  return it;
}
const press = (node, key) => {
  const event = new Event('keydown', { key });
  node.dispatchEvent(event);
  return event;
};
const type = (box, text) => { box.value = text; box.dispatchEvent(new Event('input')); };

test('the button stands beside the theme menu and opens the panel with the groups in order', async () => {
  const it = load();
  const bar = it.find('topline').children.map((n) => n.id);
  assert.deepEqual(bar, ['alpha-open', 'terminal-theme']);
  assert.equal(it.panel().open, false);
  it.find('alpha-open').click();
  await settle();
  assert.equal(it.panel().open, true);
  assert.equal(it.page.focused, it.find('alpha-filter'));
  const heads = it.panel().all().filter((n) => n.tag === 'h3').map((n) => n.textContent);
  assert.deepEqual(heads, ['Test it', 'Follow it', 'System']);
  for (const text of ['Backtest', 'Tests a rule.', 'Backtest SPY.', 'Notebooks', 'Research rules']) {
    assert.ok(it.panel().textContent.includes(text), text);
  }
});

test('a page of ours opens in a tab of its own, and their view is left alone', async () => {
  const hunt = { id: 'h', group: 'Find an idea', name: 'Edge hunt', what: 'Opens the page of the hunt.', prompt: '', call: 'page:/api/alpha/hunt' };
  const it = await opened({ tools: [...TOOLS, hunt] });
  it.buttons('Opens the page of the hunt.')[0].click();
  assert.deepEqual(it.tabs, [['/api/alpha/hunt', '_blank', 'noopener']]);
  assert.deepEqual(it.views, []);
  assert.equal(it.input.value, '');
  assert.equal(it.panel().open, false);
});

test('a click on a tool fills the message box, closes the panel and sends nothing', async () => {
  const it = await opened();
  const before = it.requests.length;
  it.buttons('Tests a rule.')[0].click();
  assert.equal(it.input.value, 'Backtest SPY.');
  assert.deepEqual(it.heard, ['Backtest SPY.']);
  assert.equal(it.page.focused, it.input);
  assert.equal(it.panel().open, false);
  assert.deepEqual(it.sent, []);
  assert.equal(it.requests.length, before);
});

test('a draft stays above the prompt of a tool or of a start button', async () => {
  const it = await opened();
  type(it.input, 'My own words');
  it.buttons('Tests a rule.')[0].click();
  assert.equal(it.input.value, 'My own words\n\nBacktest SPY.');
  const start = it.find('alpha-starts').children[0];
  type(it.input, 'My own words');
  start.click();
  assert.match(it.input.value, /^My own words\n\nHelp me find a swing idea/);
  assert.deepEqual(it.sent, []);
});

test('a prompt nobody changed, or a box of spaces, is replaced; a changed prompt is a draft', async () => {
  const it = await opened();
  type(it.input, ' \n ');
  it.buttons('Tests a rule.')[0].click();
  assert.equal(it.input.value, 'Backtest SPY.');
  it.buttons('Looks odd.')[0].click();
  assert.equal(it.input.value, 'Try <b>this</b>.');
  it.find('alpha-starts').children[0].click();
  assert.match(it.input.value, /^Help me find a swing idea/);
  it.buttons('Tests a rule.')[0].click();
  type(it.input, 'Backtest SPY. Since 2015.');
  it.buttons('Looks odd.')[0].click();
  assert.equal(it.input.value, 'Backtest SPY. Since 2015.\n\nTry <b>this</b>.');
});

test('a folded assistant or its terminal view gives way to the message box', async () => {
  const it = await opened();
  const clicked = [];
  for (const id of ['air-expand', 'air-mode-chat']) it.find(id).addEventListener('click', () => clicked.push(id));
  it.rail.className = 'collapsed';
  it.chat.className = 'hidden';
  it.buttons('Tests a rule.')[0].click();
  assert.deepEqual(clicked, ['air-expand', 'air-mode-chat']);
  assert.equal(it.page.focused, it.input);
});

test('a page entry opens its view; a view that is not there says so', async () => {
  const it = await opened();
  it.buttons('Opens a page.')[0].click();
  assert.deepEqual(it.views, ['workspace/sub-ws-notebooks']);
  assert.equal(it.panel().open, false);
  assert.equal(it.input.value, '');

  const gone = await opened({ viewOpen: () => false });
  gone.buttons('Opens a page.')[0].click();
  assert.equal(gone.panel().open, true);
  assert.ok(gone.find('alpha-note').textContent.includes('could not be opened'));
});

test('the filter keeps the tools that hold every word and hides empty groups', async () => {
  const it = await opened();
  const heads = () => it.panel().all().filter((n) => n.tag === 'h3' && it.shown(n)).map((n) => n.textContent);
  const box = it.find('alpha-filter'), backtest = it.buttons('Tests a rule.')[0];
  type(box, ' RULE  tests ');
  assert.equal(it.shown(backtest), true);
  assert.equal(it.shown(it.buttons('Opens a page.')[0]), false);
  assert.deepEqual(heads(), ['Test it']);
  type(box, 'zebra');
  assert.deepEqual(heads(), []);
  assert.equal(it.find('alpha-note').textContent, 'No tool holds these words.');
  type(box, 'back up');
  assert.deepEqual(heads(), ['System']);
  type(box, '');
  assert.deepEqual(heads(), ['Test it', 'Follow it', 'System']);
  assert.equal(it.find('alpha-note').textContent, '');
});

test('the filter finds a word written with or without its space or hyphen', async () => {
  const it = await opened();
  const heads = () => it.panel().all().filter((n) => n.tag === 'h3' && it.shown(n)).map((n) => n.textContent);
  for (const text of ['backup', 'back-up', 'scannow']) {
    type(it.find('alpha-filter'), text);
    assert.deepEqual(heads(), ['System'], text);
    assert.equal(it.find('alpha-note').textContent, '');
  }
  for (const text of ['xyz', '-']) {
    type(it.find('alpha-filter'), text);
    assert.deepEqual(heads(), [], text);
    assert.equal(it.find('alpha-note').textContent, 'No tool holds these words.');
  }
});

test('Escape closes the panel and goes no further; another key does not', async () => {
  const it = await opened();
  let further = 0;
  it.find('topline').parent.addEventListener('keydown', () => { further += 1; });
  press(it.find('alpha-filter'), 'a');
  assert.equal(it.panel().open, true);
  assert.equal(further, 1);
  assert.equal(press(it.find('alpha-filter'), 'Escape').prevented, true);
  assert.equal(it.panel().open, false);
  assert.equal(further, 1);
});

test('a name that holds HTML is shown as text', async () => {
  const it = await opened();
  const [odd] = it.buttons('Looks odd.');
  assert.ok(odd.textContent.includes('<img src=x onerror=alert(1)>'));
  assert.equal(it.panel().all().some((n) => ['img', 'b'].includes(n.tag)), false);
  odd.click();
  assert.equal(it.input.value, 'Try <b>this</b>.');
});

const marked = (it) => it.panel().all().filter((n) => n.classList.contains('alpha-mark')).map((n) => n.textContent);

test('a good status is told in plain words with nothing marked', async () => {
  const it = await opened();
  const text = it.find('alpha-system').textContent;
  for (const words of ['Terminal: running', 'Daily scan: waiting', 'Last day scanned: 2026-12-26',
    'Last backup: 2026-12-26 14:00 UTC', 'Free disk space: 20 GB', 'Version: 6f98c8f']) {
    assert.ok(text.includes(words), words);
  }
  assert.deepEqual(marked(it), []);
});

test('an old status, a failed job, a missing job and a full disk are marked', async () => {
  const jobs = { terminal: 'running', scan: 'failed', update: 'waiting', hunt: 'waiting' };
  const it = await opened({ status: { ...STATUS, written: '2026-12-27T00:44:00Z', jobs, free_disk_gb: 4.9 } });
  const found = marked(it).join('\n');
  assert.equal(marked(it).length, 4);
  for (const words of ['not written for 20 minutes', 'Daily scan: failed', 'Build line: missing', '4.9 GB']) {
    assert.ok(found.includes(words), words);
  }
  // Exactly 20 minutes and exactly 5 GB are not past the line.
  const edge = await opened({ status: { ...STATUS, written: '2026-12-27T00:45:00Z', free_disk_gb: 5 } });
  assert.deepEqual(marked(edge), []);
});

test('a started job is told with its own words as text, and never as done', async () => {
  const texts = async (started) => {
    const it = await opened({ status: { ...STATUS, started } });
    const rows = it.find('alpha-system').children.map((n) => n.textContent);
    assert.ok(!rows.join('\n').includes('is done'));
    assert.equal(it.panel().all().some((n) => n.tag === 'b'), false);
    const first = rows.findIndex((row) => row.includes('you started'));
    return [first < 0 ? [] : rows.slice(first, rows.findIndex((row) => row.startsWith('Free disk'))), marked(it)];
  };
  const lines = ['a <b>scan</b> is already running', 'bye'];
  assert.deepEqual(await texts({ scan: { state: 'ended', lines }, backup: { state: 'running', lines: ['copies'] } }),
    [['The scan you started has ended. It said:', ...lines, 'The backup you started is running.'], []]);
  const fault = '⚠ The backup you started did not finish. It said:';
  assert.deepEqual(await texts({ backup: { state: 'failed', lines } }), [[fault, ...lines], [fault]]);
  assert.deepEqual(await texts({ scan: { state: 'ended', lines: [] } }),
    [['The scan you started has ended. It said nothing.'], []]);
  assert.deepEqual(await texts(undefined), [[], []]);
});

test('the edge hunt stands by its name after the daily scan', async () => {
  const rows = (await opened()).find('alpha-system').children.map((n) => n.textContent);
  assert.equal(rows[rows.indexOf('Daily scan: waiting') + 1], 'Edge hunt: waiting');
  assert.equal(rows.some((row) => row.startsWith('hunt')), false);
});

const SYSTEM = '/api/alpha/system';
const asks = (it) => it.requests.filter(([url]) => url === SYSTEM).length;
const scanIs = (it, state, lines = []) => {
  it.answers[SYSTEM] = [200, { ...STATUS, started: { scan: { state, lines } } }];
};
const pass3s = async (it) => {
  for (const fn of it.waits.splice(0)) fn();
  await settle();
};

test('an open panel follows a started scan to its end and then asks no more', async () => {
  const it = await opened({ status: { ...STATUS, started: { scan: { state: 'ended', lines: ['old words'] } } } });
  const text = () => it.find('alpha-system').textContent;
  assert.ok(text().includes('old words'));
  scanIs(it, 'running');
  it.buttons('Scan now')[0].click();
  await settle();
  assert.equal(asks(it), 2);
  assert.ok(text().includes('The scan you started is running.') && !text().includes('old words'));
  assert.equal(it.find('alpha-ran').textContent, 'The scan was started.');
  await pass3s(it);
  assert.equal(asks(it), 3);
  // One question that gets no answer does not end the reading.
  it.answers[SYSTEM] = undefined;
  await pass3s(it);
  scanIs(it, 'failed', ['no network']);
  await pass3s(it);
  assert.ok(text().includes('The scan you started did not finish. It said:no network'));
  assert.equal(it.find('alpha-ran').textContent, '');
  assert.equal(asks(it), 5);
  await pass3s(it);
  assert.equal(asks(it), 5);
});

test('a scan that ended before the first look leaves no "was started"', async () => {
  const it = await opened();
  scanIs(it, 'ended', ['a scan is already running']);
  it.buttons('Scan now')[0].click();
  await settle();
  assert.equal(it.find('alpha-ran').textContent, '');
  assert.equal(it.waits.length, 0);
});

test('a closed panel asks nothing, and a new opening follows with one reading at a time', async () => {
  const it = await opened();
  scanIs(it, 'running');
  it.buttons('Scan now')[0].click();
  await settle();
  it.panel().close();
  await pass3s(it);
  assert.equal(asks(it), 2);
  assert.equal(it.waits.length, 0);
  it.find('alpha-open').click();
  await settle();
  assert.equal(it.find('alpha-ran').textContent, '');
  // Closed and opened again within the 3 seconds: the wait of the first opening counts no more.
  it.panel().close();
  it.find('alpha-open').click();
  await settle();
  assert.equal(asks(it), 4);
  await pass3s(it);
  assert.equal(asks(it), 5);
});

test('a refused start keeps its sentence while an older scan has ended', async () => {
  const run = [503, { detail: 'Scan and backup are not set up here.' }];
  const it = await opened({ run, status: { ...STATUS, started: { scan: { state: 'ended', lines: [] } } } });
  it.buttons('Scan now')[0].click();
  await settle();
  assert.equal(it.find('alpha-ran').textContent, 'Scan and backup are not set up here.');
});

test('with no started job the panel asks once at its opening', async () => {
  const it = await opened();
  await pass3s(it);
  assert.equal(asks(it), 1);
});

test('a scan or a backup older than 2 days, or not known, is marked', async () => {
  const marks = async (more) => marked(await opened({ status: { ...STATUS, ...more } }));
  // NOW is 2026-12-27 01:05 UTC.
  assert.deepEqual(await marks({ last_backup: '2026-12-24T01:05:00Z' }), ['⚠ Last backup: 2026-12-24 01:05 UTC']);
  assert.deepEqual(await marks({ last_backup: '2026-12-26T01:05:00Z' }), []);
  assert.deepEqual(await marks({ last_backup: '2026-12-25T01:05:00Z' }), []);
  // A day is as old as its end: the 25th is not yet 2 days old on the 27th, the 24th is.
  assert.deepEqual(await marks({ last_scan_day: '2026-12-25' }), []);
  assert.deepEqual(await marks({ last_scan_day: '2026-12-24' }), ['⚠ Last day scanned: 2026-12-24']);
  assert.deepEqual(await marks({ last_scan_day: undefined, last_backup: undefined }),
    ['⚠ Last day scanned: not known', '⚠ Last backup: not known']);
  assert.deepEqual(await marks({ last_scan_day: 'soon' }), ['⚠ Last day scanned: soon']);
  assert.deepEqual(await marks({ last_backup: null }), ['⚠ Last backup: not known']);
});

test('no scan since the last update is told without a mark', async () => {
  const it = await opened({ status: { ...STATUS, last_scan_day: null } });
  const rows = it.find('alpha-system').children.map((n) => n.textContent);
  assert.ok(rows.includes('Last day scanned: none since the last update; it runs by itself'), rows.join('\n'));
  assert.deepEqual(marked(it), []);
});

test('an empty status does not break the panel, and no status says so', async () => {
  const empty = await opened({ status: {} });
  assert.ok(marked(empty).join('\n').includes('does not say when it was written'));
  const none = await opened({ status: null });
  assert.equal(none.find('alpha-system').textContent, 'System status is not set up here.');
  assert.ok(none.buttons('Tests a rule.').length);
});

test('the two buttons ask for their job and show the answer', async () => {
  const it = await opened();
  it.buttons('Scan now')[0].click();
  it.buttons('Back up now')[0].click();
  await settle();
  assert.deepEqual(it.requests.filter(([, body]) => body !== undefined), [
    ['/api/alpha/system/run', '{"action":"scan"}'], ['/api/alpha/system/run', '{"action":"backup"}'],
  ]);
  assert.equal(it.find('alpha-ran').textContent, 'The backup was started.');
  const busy = await opened({ run: [409, { detail: 'A scan is already running.' }] });
  busy.buttons('Scan now')[0].click();
  await settle();
  assert.equal(busy.find('alpha-ran').textContent, 'A scan is already running.');
  assert.equal(busy.buttons('Scan now')[0].disabled, false);
});

const SETTINGS = '/api/alpha/owner-settings';
const saves = (it) => it.requests.filter(([url, body]) => url === SETTINGS && body !== undefined);
const contactField = (it) => it.find('alpha-contact').all().find((n) => n.tag === 'input');

test('a saved contact is sent once, the field is emptied and the line says set', async () => {
  const it = await opened();
  const state = it.find('alpha-contact-state'), field = contactField(it);
  assert.equal(state.textContent, 'SEC contact: not set');
  assert.equal(field.placeholder, 'Firstname Lastname name@example.com');
  it.buttons('Save')[0].click();
  await settle();
  assert.deepEqual(saves(it), [], 'an empty field sends nothing');
  field.value = 'Test Person test@example.invalid';
  it.answers[SETTINGS] = [200, { sec_contact: true }];
  it.buttons('Save')[0].click();
  await settle();
  assert.deepEqual(saves(it), [[SETTINGS, '{"sec_contact":"Test Person test@example.invalid"}']]);
  assert.equal(field.value, '');
  assert.equal(state.textContent, 'SEC contact: set');
  assert.ok(it.find('alpha-contact').textContent.includes('The SEC asks every program for a name and an ' +
    'email address. It is stored on this Mac and sent to the SEC only.'));
  it.answers[SETTINGS] = [200, { sec_contact: false }];
  it.buttons('Remove')[0].click();
  await settle();
  assert.equal(saves(it).at(-1)[1], '{"sec_contact":""}');
  assert.equal(state.textContent, 'SEC contact: not set');
});

test('a contact that is refused keeps the field and shows the sentence as text', async () => {
  const it = await opened({ contact: [400, { detail: 'Type a name <b>without</b> accents.' }] });
  const field = contactField(it);
  field.value = 'Zo\u00eb';
  it.buttons('Save')[0].click();
  await settle();
  assert.equal(it.find('alpha-contact-state').textContent, 'Type a name <b>without</b> accents.');
  assert.equal(field.value, 'Zo\u00eb');
});

test('a list that cannot be read says so and leaves the system part', async () => {
  const it = await opened({ tools: null });
  assert.ok(it.find('alpha-note').textContent.includes('could not be read'));
  assert.ok(it.find('alpha-system').textContent.includes('Terminal: running'));
});

const LIST = '/api/alpha/tools';
const noteOf = (it) => it.find('alpha-note').textContent;

test('words typed before the list arrives are judged when it is there', async () => {
  const rows = (it) => it.panel().all().filter((n) => n.className === 'alpha-tool' && it.shown(n));
  for (const [words, names, said] of [['backtest', ['Backtest'], ''], ['zebra', [], 'No tool holds these words.']]) {
    let arrive;
    const it = await opened({ tools: new Promise((done) => { arrive = done; }) });
    type(it.find('alpha-filter'), words);
    assert.equal(noteOf(it), '', words);
    arrive(TOOLS);
    await settle();
    assert.deepEqual(rows(it).map((n) => n.children[0].textContent), names);
    assert.equal(noteOf(it), said);
  }
});

test('the reason for a list that cannot be read stays while the owner types', async () => {
  const it = load();
  it.answers[LIST] = [500, { detail: 'The tool x.toml is damaged.' }];
  it.find('alpha-open').click();
  await settle();
  const reason = 'The list of tools could not be read: The tool x.toml is damaged.';
  assert.equal(noteOf(it), reason);
  for (const [words, system] of [['trend', false], ['back up', true], ['', true]]) {
    type(it.find('alpha-filter'), words);
    assert.equal(noteOf(it), reason, words);
    assert.equal(it.shown(it.find('alpha-system-part')), system, words);
  }
  it.panel().close();
  it.answers[LIST] = [200, TOOLS];
  it.find('alpha-open').click();
  await settle();
  assert.equal(noteOf(it), '');
  type(it.find('alpha-filter'), 'zebra');
  assert.equal(noteOf(it), 'No tool holds these words.');
});

test('an answer for an opening that is over changes nothing', async () => {
  let fail;
  const it = await opened({ tools: new Promise((_, no) => { fail = no; }) });
  it.panel().close();
  it.answers[LIST] = [200, TOOLS];
  it.find('alpha-open').click();
  await settle();
  fail(new Error('too late'));
  await settle();
  assert.equal(noteOf(it), '');
  assert.equal(it.buttons('Tests a rule.').length, 1);
});

test('the start buttons stand above the message box while the chat is empty', () => {
  const it = load();
  const row = it.find('alpha-starts');
  const order = it.chat.children.map((n) => n.id);
  assert.ok(order.indexOf('air-msgs') < order.indexOf('alpha-starts'));
  assert.ok(order.indexOf('alpha-starts') < order.indexOf('air-composer'));
  it.welcome(true);
  assert.equal(row.hidden, false);
  const names = row.children.map((n) => n.textContent);
  assert.deepEqual(names, ['Find an idea', 'Test a setup', 'What matches today?', 'My ideas', 'Carry on']);
  const texts = row.children.map((button) => {
    button.click();
    assert.equal(it.page.focused, it.input);
    assert.equal(it.heard.at(-1), it.input.value);
    return it.input.value;
  });
  assert.equal(new Set(texts).size, 5);
  assert.ok(texts.every((t) => t.length > 0 && t.length < 200 && !t.startsWith('/')));
  // What matches today asks for the rule first; My ideas reads the saved ones before the ledger.
  const inOrder = (text, words) => {
    const at = words.map((word) => text.indexOf(word));
    assert.ok(at.every((place, i) => place >= 0 && (i === 0 || place > at[i - 1])), text);
  };
  inOrder(texts[2], ['Ask me for the rule', 'scan_setup from alpha_terminal.setup_lab']);
  inOrder(texts[3], ['saved_ideas from alpha_terminal.ideas.saved', 'read_rows from alpha_terminal.engine.ledger']);
  assert.deepEqual(it.sent, []);
  it.welcome(false);
  assert.equal(row.hidden, true);
  it.welcome(true);
  assert.equal(row.hidden, false);
});

test('our style holds the rules for their page, and what it names is in their page', () => {
  const it = load();
  const style = it.page.head.children.map((n) => n.textContent).join('\n').replace(/\s+/g, ' ');
  for (const rule of [
    '@media (min-width: 1420px) { #topline { gap: 10px; } #rail-guide, #rail-data { white-space: nowrap; letter-spacing: .04em; } }',
    '#alpha-panel button:not(.alpha-tool) { padding: 6px 12px; background: var(--bg2); border-color: var(--line-strong); }',
    '#md-form { max-width: 100%; box-sizing: border-box; }',
    '#md-location { overflow-wrap: anywhere; }',
    '.ml-hist-name { flex: 0 1 220px; min-width: 60px; }',
    '#news-articles-body { flex-shrink: 0; }',
    '#wsx-err { z-index: 3; }',
  ]) assert.ok(style.includes(rule), rule);
  assert.ok(!style.includes('1400px'));
  const theirs = ['index.html', 'style.css', 'app.js'].map((name) =>
    fs.readFileSync(new URL('../../../lse_terminal/ui/static/' + name, import.meta.url), 'utf8')).join('\n');
  const selectors = [...style.matchAll(/([^{}]+)\{/g)].map((found) => found[1]).join(' ');
  const named = new Set([...selectors.matchAll(/[#.]([a-z][\w-]*)/g)].map((found) => found[1]));
  const outside = [...named].filter((name) => !name.startsWith('alpha-'));
  assert.deepEqual(outside.sort(),
    ['md-form', 'md-location', 'ml-hist-name', 'news-articles-body', 'rail-data', 'rail-guide', 'topline', 'wsx-err']);
  assert.match(fs.readFileSync(new URL('../../../lse_terminal/ui/static/index.html', import.meta.url), 'utf8'), /id="wsx-err"/);
  for (const name of outside) assert.match(theirs, new RegExp(`(?<![\\w-])${name}(?![\\w-])`), name);
});
