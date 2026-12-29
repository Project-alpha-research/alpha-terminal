// Our last script in their page, loaded directly after their app.js (see assistant_claude.py),
// because it wraps functions of theirs that exist only then; assistant.js and ui.js run before them.
// Its parts: our lines under the report of RUN, RUN on an empty script in both editors and on a page
// to read, their hidden answers at the bottom of the page, our folders closed at the start, what a
// lot is on the Manual page, and the Dashboard's colours after a change of theme.
// A part that fails leaves the others working and is named in one console warning.
(() => {
  const $ = (id) => document.getElementById(id);
  const EMPTY = 'The script is empty.';
  const TO_READ = 'This is a page to read, not a script. Open a .py file, then press RUN.';

  // Their function of this name. Asked for at the start, so that a renamed one stops only our part.
  function theirs(name) {
    if (typeof window[name] !== 'function') throw new Error(`their ${name} is gone`);
    return window[name];
  }

  function addStyle(text) {
    const style = document.createElement('style');
    style.textContent = text;
    document.head.append(style);
  }

  // Why: their report knows only its own figures, so a rule that reads the future looks great in it.
  // The words come from our engine (engine/run_lines.py).
  function runReport() {
    const print = theirs('pyTermReport');
    theirs('pyTermConsole');
    window.pyTermReport = (...args) => {
      print(...args);
      const [res, , term] = args;
      const ours = Object.keys(res.stats ?? {}).some((key) => key.startsWith('alpha'));
      const lines = ours ? res.alpha?.alphaRunLines ?? []
        : [{ text: "This run did not use ALPHA's engine.", warn: false }];
      const out = term || pyTermConsole().term;
      // White on red: with both colours set it can be read in each theme.
      for (const { text, warn } of lines) out.write(warn ? `  \x1b[97;41m${text}\x1b[0m\r\n` : `  ${text}\r\n`);
    };
  }

  function runInAlgoDevelopment() {
    const run = theirs('pyRun');
    theirs('pyShowErr');
    if (!('open' in py)) throw new Error('their name of the open file is gone'); // `py` is in app.js
    window.pyRun = (...args) => {
      // They run each open file as Python, also a page of the library.
      if (py.open && !py.open.endsWith('.py')) return pyShowErr(TO_READ);
      return $('py-code').value.trim() ? run(...args) : pyShowErr(EMPTY);
    };
  }

  function emptyInIde() {
    const run = theirs('wsxRun');
    theirs('wsxShowErr');
    if (!wsx.bufs) throw new Error('their list of open files is gone'); // `wsx` is in app.js
    window.wsxRun = (...args) => {
      // Their own answers stay for a data tab, for no open file and for a file that is not Python.
      const python = !wsx.data && wsx.open?.endsWith('.py');
      const text = python ? wsx.bufs[wsx.open]?.content : undefined;
      if (text !== undefined && !text.trim()) return wsxShowErr(EMPTY);
      // They take an error away only when a file is opened, and ours is no longer true.
      const error = $('wsx-err');
      if (error.textContent === EMPTY) error.classList.add('hidden');
      return run(...args);
    };
  }

  // Why: they answer a click in #status, which is hidden on every page but the chart.
  function hiddenAnswers() {
    const SHOWN_MS = 8000, ASKED_MS = 10000;
    const pricePoll = theirs('setPricePollError');
    const status = $('status');
    const line = document.createElement('div');
    line.id = 'alpha-answer';
    line.setAttribute('role', 'status');
    addStyle(`
#alpha-answer:not(:empty) { position: fixed; left: 50%; bottom: 12px; transform: translateX(-50%); z-index: 95;
  box-sizing: border-box; max-width: calc(100vw - 24px); padding: 6px 12px; overflow: hidden; pointer-events: none;
  text-overflow: ellipsis; white-space: nowrap; border: 1px solid var(--line-strong); border-radius: 4px;
  background: var(--panel); color: var(--text); font-size: 13px; }`);
    document.body.append(line);

    let asked = -Infinity, timer;
    for (const kind of ['click', 'keydown']) {
      document.addEventListener(kind, () => { asked = Date.now(); }, true);
    }
    const show = () => {
      const text = status.textContent;
      if (!text || !status.classList.contains('hidden') || Date.now() - asked > ASKED_MS) return;
      if (/^(loading|error: candles failed)/.test(text)) return;
      line.textContent = text;
      clearTimeout(timer);
      timer = setTimeout(() => { line.textContent = ''; }, SHOWN_MS);
    };
    const observer = new MutationObserver(show);
    observer.observe(status, { childList: true });
    // Their price poll writes the old text again, with or without its own message, also just after a
    // click. What it writes is no answer; what was written before it still is one.
    window.setPricePollError = (...args) => {
      if (observer.takeRecords().length) show();
      pricePoll(...args);
      observer.takeRecords();
    };
  }

  // Why: a folder is open when nobody closed it, so our pages and tables stood above the owner's
  // files in each list. Their lists read these two objects, and nothing is drawn before this script.
  function closedFolders() {
    if (!wsx.closedDirs) throw new Error('their list of closed folders is gone');
    state.dataTreeOpen = { 'ALPHA Home': false, ...state.dataTreeOpen }; // `state` is in app.js
    wsx.closedDirs['alpha-library'] ??= true;
  }

  // Why: their `getContractSpec` counts a lot of a name it does not know as 100,000 units, and their
  // page does not say so. Only the first child grows: the second is an empty box for messages.
  function manualLot() {
    addStyle(`
#manual-backtest:not(.hidden) { display: flex; flex-direction: column; }
#manual-backtest > :first-child { flex: 1; min-height: 0; }
#manual-backtest::before { content: "Size: 1 lot is 1 share of a US stock or fund that this page knows. With another file name it can be 100,000 shares, and 0.01 lot is then 1,000 shares. Orders fill at their own price, also when the market jumps over it, so results can look better than real trading.";
  flex: none; padding: 5px 12px; font-size: 12px; color: var(--text); background: var(--panel);
  border-bottom: 1px solid var(--edge); }`);
  }

  // Why: their Dashboard puts the colours into each widget when it draws, and only then.
  function dashboardColours() {
    theirs('dashRender');
    window.addEventListener('theme-change', () => {
      const dash = $('dash');
      const place = dash.querySelector('.dash-body')?.scrollTop;
      // No body: the boards are still loading, and they are drawn with the new colours after it.
      if (place === undefined || dash.classList.contains('hidden') || $('dash-editor')) return;
      dashRender();
      dash.querySelector('.dash-body').scrollTop = place;
    });
  }

  const problems = [];
  const start = (part) => {
    try {
      part();
    } catch (error) {
      problems.push(`${part.name}: ${error}`);
    }
  };
  for (const part of [runReport, runInAlgoDevelopment, emptyInIde, hiddenAnswers, closedFolders, manualLot]) {
    start(part);
  }
  // Their dash.js comes after this script, so its part starts when the whole page is read.
  document.addEventListener('DOMContentLoaded', () => {
    start(dashboardColours);
    if (problems.length) console.warn('ALPHA: a part of our last page script did not start:', problems.join('; '));
  });
})();
