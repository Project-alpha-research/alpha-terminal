// Runs a Home widget against their own bridge (lse_terminal/ui/static/dash/dash.js).
// Why: a widget is JavaScript that only their dashboard runs, so a Python test cannot see
// whether it works. Loading their real file means `dashClean` and `dashCall` are the ones
// the owner's dashboard uses, and a change on their side shows up here.
import fs from 'node:fs';
import vm from 'node:vm';

const dashSrc = fs.readFileSync(
  new URL('../../../lse_terminal/ui/static/dash/dash.js', import.meta.url), 'utf8');

// `answers` maps a path (the part before "?") to a JSON body; any other path answers 404.
export function loadDash(answers = {}) {
  const fetched = [];
  const c = {
    fetched, window: {},
    state: { symbol: 'EUR/USD', timeframe: '1h', provider: 'lse' },
    document: { hidden: false, getElementById: () => null, documentElement: { classList: { contains: () => true } } },
    getComputedStyle: () => ({ getPropertyValue: () => '', fontFamily: 'sans-serif' }),
    priceDeskPrices: async (provider, symbols) => symbols.map((s) => ({ symbol: s, price: 1 })),
    fetch: async (url) => {
      fetched.push(url);
      const path = url.split('?')[0];
      const known = Object.prototype.hasOwnProperty.call(answers, path);
      // `{ __error: 'text' }` stands for a route that fails with that detail.
      if (known && answers[path] && answers[path].__error) {
        return { ok: false, status: 500, json: async () => ({ detail: answers[path].__error }) };
      }
      return { ok: known, status: known ? 200 : 404, json: async () => (known ? answers[path] : { detail: 'not found' }) };
    },
    URLSearchParams, encodeURIComponent, JSON, Promise, Math, Number, String, Object, Array, Date, Map, Set, Error,
    setTimeout, clearTimeout, setInterval: () => 0, console,
  };
  vm.createContext(c);
  vm.runInContext(dashSrc + '\n;globalThis.__t = { dash, dashClean, DASH_CALLS, DASH_CALLS_PER_WIDGET, ' +
    'DASH_CALLS_PER_BOARD, DASH_CODE_MAX, DASH_EVERY, dashCall, dashOnMessage };', c);
  return { ...c.__t, fetched };
}

// Their page has a ResizeObserver, which calls once when it starts to look. No box here has a width, so
// no table is wider than its box.
class ResizeObserver {
  constructor(fn) { this.fn = fn; }
  observe() { this.fn(); }
}

const DRAWS = ['number', 'line', 'bars', 'share', 'table', 'text', 'canvas'];

// The `lse` of their widget frame (widget.js, lines 55 to 75): the same methods and the same
// mapping from arguments to the bridge's call, each sent through `dash.dashCall`.
function makeLse(dash, rec, calls) {
  const call = (method, args) => { calls.push(method); return dash.dashCall(rec, method, args); };
  const lse = {
    candles: (o) => call('candles', o),
    prices: (symbols) => call('prices', symbols),
    instruments: (query, limit) => call('instruments', { query, limit }),
    chart: () => call('chart'),
    options: {
      underlyings: () => call('options.underlyings'),
      chain: (underlying, o) => call('options.chain', Object.assign({ underlying }, o || {})),
      flow: (o) => call('options.flow', o || {}),
    },
    macro: {
      catalog: (o) => call('macro.catalog', o || {}),
      series: (symbol, o) => call('macro.series', Object.assign({ symbol }, o || {})),
    },
    calendar: (o) => call('calendar', o || {}),
    screener: () => call('screener'),
    news: () => call('news'),
    mydata: {
      list: () => call('mydata.list'),
      rows: (name) => call('mydata.rows', { name }),
    },
  };
  return lse;
}

const METHODS = ['candles', 'prices', 'instruments', 'chart', 'options.underlyings', 'options.chain', 'options.flow',
  'macro.catalog', 'macro.series', 'calendar', 'screener', 'news', 'mydata.list', 'mydata.rows'];

function makeUi(draws) {
  const ui = { theme: { up: 'the up colour', down: 'the down colour' }, compact: (v) => String(v) };
  // Each helper returns its element, as theirs do; a test reads the style a widget sets on it.
  for (const kind of DRAWS) {
    ui[kind] = (...args) => {
      const el = { style: {} };
      draws.push({ kind, args, el });
      return el;
    };
  }
  ui.row = (fn) => { draws.push({ kind: 'row', args: [] }); return fn(); };
  return ui;
}

// What the widget frame has besides `lse`: a `parent` and a `window`, joined to their real page.
// Why: our widgets ask the page's screener handler directly (see `alphaScreener`), so the shim
// must meet the same sender check, allowlist and limits as widget.js does: `parent.postMessage`
// is their `dashOnMessage`, and their reply comes back through the frame window's `postMessage`.
function makeFrame(dash, rec, calls, asked) {
  const listeners = [];
  const frameWindow = {
    postMessage: (reply) => {
      for (const fn of [...listeners]) fn({ source: parent, data: reply });
    },
  };
  const parent = {
    postMessage: (msg) => {
      if (msg && typeof msg.method === 'string') {
        calls.push(msg.method);
        asked.push({ method: msg.method, args: msg.args });
      }
      dash.dashOnMessage({ data: msg, origin: 'null', source: frameWindow });
    },
  };
  const window = {
    addEventListener: (type, fn) => { if (type === 'message') listeners.push(fn); },
    removeEventListener: (type, fn) => {
      const i = listeners.indexOf(fn);
      if (type === 'message' && i >= 0) listeners.splice(i, 1);
    },
  };
  rec.frame = { isConnected: true, contentWindow: frameWindow };
  return { parent, window };
}

// Runs one widget's code once; `error` is the thrown message, or null. `rec` is the record
// their page keeps for the widget, so a test can read its call count. `now` (an ISO time) sets the
// widget's clock: `Date.now()` and `new Date()` give it, so a test of "how old" does not age. Without
// it the clock stands in the week of the fixtures; else each table would be old data one day.
export async function runWidget(dash, code, { now = '2026-12-08T14:30:00Z' } = {}) {
  for (const method of METHODS) {
    if (!Object.prototype.hasOwnProperty.call(dash.DASH_CALLS, method)) {
      throw new Error(`Their bridge has no data call named ${method}.`);
    }
  }
  const draws = [], calls = [], asked = [];
  const rec = { key: 'alpha-widget', widget: { code }, onStatus() {}, calls: [] };
  const lse = makeLse(dash, rec, calls);
  const { parent, window } = makeFrame(dash, rec, calls, asked);
  dash.dash.recs.set(rec.key, rec);
  const sandbox = vm.createContext({ parent, window, ResizeObserver, TextDecoder });
  const fixed = Date.parse(now);
  vm.runInContext(`Date = class extends Date {
    constructor(...a) { if (a.length === 0) super(${fixed}); else super(...a); }
    static now() { return ${fixed}; }
  };`, sandbox);
  const body = vm.runInContext(`(async function (lse, ui, el) {\n${code}\n})`, sandbox);
  let error = null;
  try { await body(lse, makeUi(draws), {}); }
  catch (e) { error = String((e && e.message) || e); }
  // What a widget hides is not on the owner's screen.
  const seen = draws.filter((d) => d.el?.style.display !== 'none');
  return { draws: seen, calls, asked, error, rec };
}

// `_common.js` alone, in a fresh context, with every other `__ALPHA_*__` token filled with `{}`.
// Why: its helpers (alphaColumns, alphaRows, alphaFooter) are plain functions, so a test can call
// them without a board; the words the board builder puts in the tokens do not matter to them.
export function loadCommon(more = {}) {
  // The one list a helper needs as it is: the board holds it filled.
  const [, currencies] = /const ALPHA_CURRENCIES = (\[.*?\]);/.exec(fs.readFileSync(process.env.ALPHA_BOARD_JSON, 'utf8')
    .replaceAll('\\"', '"'));
  const src = fs.readFileSync(new URL('../../widgets/_common.js', import.meta.url), 'utf8')
    .replace('__ALPHA_CURRENCIES__', currencies)
    .replace(/__ALPHA_[A-Z_]+__/g, '{}');
  const ctx = vm.createContext({ ResizeObserver, ...more });
  vm.runInContext(src + '\n;globalThis.__f = { alphaColumns, alphaRows, alphaFooter, alphaMarket };', ctx);
  return ctx.__f;
}
