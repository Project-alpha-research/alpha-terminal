// Our last script in their page, loaded directly after their app.js (see assistant_claude.py),
// because it wraps functions of theirs that exist only then; assistant.js and ui.js run before them.
// Its parts: our lines under the report of RUN, RUN on an empty script in both editors, their
// hidden answers at the bottom of the page, and the Dashboard's colours after a change of theme.
// A part that fails leaves the others working and is named in one console warning.
(() => {
  const $ = (id) => document.getElementById(id);
  const EMPTY = 'The script is empty.';

  // Their function of this name. Asked for at the start, so that a renamed one stops only our part.
  function theirs(name) {
    if (typeof window[name] !== 'function') throw new Error(`their ${name} is gone`);
    return window[name];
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
      for (const { text, warn } of lines) out.write(warn ? `  \x1b[31m${text}\x1b[0m\r\n` : `  ${text}\r\n`);
    };
  }

  function emptyInAlgoDevelopment() {
    const run = theirs('pyRun');
    theirs('pyShowErr');
    window.pyRun = (...args) => ($('py-code').value.trim() ? run(...args) : pyShowErr(EMPTY));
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
    const SHOWN_MS = 8000, ASKED_MS = 10000, AT_ONCE_MS = 500;
    const status = $('status');
    const line = document.createElement('div');
    line.id = 'alpha-answer';
    line.setAttribute('role', 'status');
    const style = document.createElement('style');
    style.textContent = `
#alpha-answer:not(:empty) { position: fixed; left: 50%; bottom: 12px; transform: translateX(-50%); z-index: 95;
  box-sizing: border-box; max-width: calc(100vw - 24px); padding: 6px 12px; overflow: hidden; pointer-events: none;
  text-overflow: ellipsis; white-space: nowrap; border: 1px solid var(--line-strong); border-radius: 4px;
  background: var(--panel); color: var(--text); font-size: 13px; }`;
    document.head.append(style);
    document.body.append(line);

    let asked = -Infinity, last = status.textContent, timer;
    for (const kind of ['click', 'keydown']) {
      document.addEventListener(kind, () => { asked = Date.now(); }, true);
    }
    new MutationObserver(() => {
      const text = status.textContent;
      // Their price poll writes the old text again: the same text is an answer only right after a
      // click, as when the same table is clicked twice.
      const limit = text === last ? AT_ONCE_MS : ASKED_MS;
      last = text;
      if (!text || !status.classList.contains('hidden') || Date.now() - asked > limit) return;
      if (/^(loading|error: candles failed)/.test(text)) return;
      line.textContent = text;
      clearTimeout(timer);
      timer = setTimeout(() => { line.textContent = ''; }, SHOWN_MS);
    }).observe(status, { childList: true });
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
  for (const part of [runReport, emptyInAlgoDevelopment, emptyInIde, hiddenAnswers]) start(part);
  // Their dash.js comes after this script, so its part starts when the whole page is read.
  document.addEventListener('DOMContentLoaded', () => {
    start(dashboardColours);
    if (problems.length) console.warn('ALPHA: a part of our last page script did not start:', problems.join('; '));
  });
})();
