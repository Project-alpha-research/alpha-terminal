// Our first script in their page, loaded directly before their app.js (see assistant_claude.py).
// It has three parts: the assistant's first choice, the ALPHA panel (its data comes from
// alpha_panel.py) and the start buttons of an empty chat. A part that fails leaves the others
// working and is named in one console warning.
(() => {
  const $ = (id) => document.getElementById(id);

  function make(tag, { id = '', className = '', text = '' } = {}) {
    const node = document.createElement(tag);
    if (id) node.id = id;
    if (className) node.className = className;
    // Always as text: a name or an answer that holds HTML must never become part of the page.
    if (text) node.textContent = text;
    return node;
  }

  function button(options, onClick) {
    const node = make('button', options);
    node.type = 'button';
    node.addEventListener('click', onClick);
    return node;
  }

  // Puts the text in the message box and stops there: the owner reads it and sends it. A draft of the
  // owner stays above it; a prompt of ours that nobody changed is no draft.
  const filled = new Set();
  function fill(text) {
    if ($('ai-rail').classList.contains('collapsed')) $('air-expand').click();
    if ($('air-chat').classList.contains('hidden')) $('air-mode-chat').click();
    const box = $('air-input');
    const draft = filled.has(box.value) ? '' : box.value.trimEnd();
    filled.add(text);
    box.value = draft ? `${draft}\n\n${text}` : text;
    box.dispatchEvent(new Event('input', { bubbles: true }));
    box.focus();
  }

  // Why: their page always starts on an assistant that runs on LSE's servers, which never reaches
  // ALPHA's engine or ledger. app.js keeps the chosen assistant to itself, so we work through the
  // two calls it makes for its first choice and the rows of its model menu.
  function assistant() {
    const LIMIT_MS = 6000;
    const WARNING = "This assistant runs on LSE's servers. Its tests do not use ALPHA's engine " +
      'and are not recorded. Choose Claude for ALPHA research.';
    const models = TerminalModels;

    const asked = fetch('/api/ai/status')
      .then((response) => response.json())
      .then(({ meta }) => meta.claude.installed === true && meta.claude.authed === true)
      .catch(() => false);
    const signedIn = Promise.race([
      asked,
      new Promise((done) => setTimeout(done, LIMIT_MS, false)),
    ]);
    const menu = $('air-picker-menu');
    const chosen = () => menu.querySelector('[aria-current][data-provider]')?.dataset.provider;
    let claude = false, answered = false, clicked = false;
    // Their page makes no first choice while LSE's list is offline, so we click Claude's row. Only
    // the first answer counts: after it, an LSE model on an empty chat is the owner's own choice.
    const chooseOffline = () => {
      const status = models.state.catalogueStatus;
      if (answered || !status) return;
      answered = true;
      if (status !== 'offline' || !claude || chosen() !== models.deepseek) return;
      if (!$('air-welcome')) return;
      clicked = true;
      menu.querySelector('[data-pick-id="claude"]')?.click();
    };
    const refresh = models.refreshCatalogue;
    const theirs = models.defaultManaged;
    models.refreshCatalogue = async (...args) => {
      claude = await signedIn;
      const changed = await refresh(...args);
      chooseOffline();
      return changed;
    };
    models.defaultManaged = () => {
      // They ask late when the list comes back, and only while this model is chosen: it stays.
      if (clicked) return models.deepseek;
      return claude ? 'claude' : theirs();
    };

    const line = make('div', { text: WARNING });
    line.hidden = true;
    line.setAttribute('role', 'note');
    line.style.cssText = 'flex:none;margin:0 14px;font-size:12px;line-height:1.4;color:var(--text)';
    $('air-composer').before(line);
    new MutationObserver(() => {
      const id = chosen();
      line.hidden = !(id && models.managed(id));
    }).observe(menu, { childList: true });
  }

  // Their colour variables only, so every theme of theirs fits. The button is sticky because on a
  // narrow window their top bar runs past the right edge and would take the button with it. The last
  // rules are for parts of their page: our button must not break their bar, and text stays in its box.
  const STYLE = `
#alpha-open { flex: none; position: sticky; right: 8px; z-index: 2; min-height: 26px; padding: 2px 9px;
  background: var(--panel); border-color: var(--line-strong); font-size: 12px; font-weight: 600; }
#alpha-open:hover { background: var(--hover); }
#alpha-panel { margin: auto; padding: 0; width: min(860px, calc(100vw - 16px)); max-width: none;
  max-height: calc(100vh - 32px); overflow-y: auto; border: 1px solid var(--edge); border-radius: 4px;
  background: var(--panel); color: var(--text); font-size: 13px; line-height: 1.45; }
#alpha-panel::backdrop { background: var(--overlay, rgba(0, 0, 0, .5)); }
#alpha-panel [hidden] { display: none; }
#alpha-panel button:not(.alpha-tool) { padding: 6px 12px; background: var(--bg2); border-color: var(--line-strong); }
#alpha-top { position: sticky; top: 0; display: flex; gap: 8px; align-items: center; padding: 10px 14px;
  background: var(--panel); border-bottom: 1px solid var(--edge); }
#alpha-filter { flex: 1; min-width: 0; padding: 6px 8px; }
#alpha-groups { padding: 0 14px 14px; }
#alpha-note:not(:empty) { padding: 10px 14px 0; }
#alpha-panel h3 { margin: 14px 0 6px; color: var(--title); font-size: 12px; }
.alpha-list { display: grid; grid-template-columns: repeat(auto-fill, minmax(min(100%, 340px), 1fr)); gap: 6px; }
.alpha-tool { display: block; padding: 8px 10px; background: var(--bg2); text-align: left;
  overflow-wrap: anywhere; }
.alpha-tool:hover { background: var(--hover); }
.alpha-tool span { display: block; }
.alpha-tool .alpha-name { font-weight: 600; }
.alpha-tool .alpha-prompt { margin-top: 4px; color: var(--dim); font-size: 12px; }
#alpha-system-part { margin-bottom: 8px; overflow-wrap: anywhere; }
#alpha-system-part button { margin: 8px 8px 0 0; }
#alpha-contact { margin-top: 12px; }
#alpha-contact input { display: block; box-sizing: border-box; width: min(100%, 420px); margin-top: 6px; padding: 6px 8px; }
#alpha-contact .alpha-dim { margin-top: 6px; color: var(--dim); font-size: 12px; }
#alpha-panel .alpha-mark { color: var(--err); font-weight: 600; }
#alpha-panel :focus-visible, #alpha-starts :focus-visible { outline: 2px solid var(--accent-bar); outline-offset: 1px; }
#alpha-starts { flex: none; display: flex; flex-wrap: wrap; gap: 6px; padding: 4px 12px; }
#alpha-starts button { padding: 5px 10px; border-radius: 16px; background: transparent; font-size: 12px; }
#alpha-starts button:hover { background: var(--hover); }
@media (min-width: 1400px) {
  #topline { gap: 10px; }
  #rail-guide, #rail-data { white-space: nowrap; letter-spacing: .04em; }
}
#md-form { max-width: 100%; box-sizing: border-box; }
#md-location { overflow-wrap: anywhere; }
.ml-hist-name { flex: 0 1 220px; min-width: 60px; }
#news-articles-body { flex-shrink: 0; }`;

  const JOBS = { terminal: 'Terminal', scan: 'Daily scan', update: 'Update', line: 'Build line' };
  const WORKING = ['running', 'waiting'];
  const OLD_MS = 20 * 60 * 1000;
  const LOW_DISK_GB = 5;
  const DAY_MS = 24 * 60 * 60 * 1000;
  // Also true when the time is not known: the comparison with NaN is false.
  const oldWork = (time) => !(Date.now() - time <= 2 * DAY_MS);
  const minute = (stamp) => (stamp ? `${String(stamp).slice(0, 16).replace('T', ' ')} UTC` : 'not known');

  // The status as [sentence, needs attention] pairs.
  function statusLines(status) {
    const written = Date.parse(status.written);
    const lines = [];
    if (Number.isNaN(written)) lines.push(['This status does not say when it was written.', true]);
    else if (Date.now() - written > OLD_MS) {
      lines.push([`This status was not written for 20 minutes. Last written: ${minute(status.written)}.`, true]);
    } else lines.push([`Status written: ${minute(status.written)}`, false]);
    const jobs = status.jobs ?? {};
    for (const job of new Set([...Object.keys(JOBS), ...Object.keys(jobs)])) {
      const state = jobs[job] ?? 'missing';
      lines.push([`${JOBS[job] ?? job}: ${state}`, !WORKING.includes(state)]);
    }
    lines.push([`Last day scanned: ${status.last_scan_day ?? 'not known'}`,
      oldWork(Date.parse(status.last_scan_day) + DAY_MS)]); // a day is as old as its end
    lines.push([`Last backup: ${minute(status.last_backup)}`, oldWork(Date.parse(status.last_backup))]);
    for (const [action, state] of Object.entries(status.started ?? {})) {
      const failed = state === 'failed';
      lines.push([failed ? `The ${action} you started did not finish. The reason is in ${action}.log.`
        : `The ${action} you started is ${state}.`, failed]);
    }
    const disk = status.free_disk_gb;
    if (typeof disk !== 'number') lines.push(['Free disk space: not known', false]);
    else lines.push([`Free disk space: ${disk} GB`, disk < LOW_DISK_GB]);
    lines.push([`Version: ${status.version ?? 'not known'}`, false]);
    lines.push([`Newest version taken in: ${status.version_taken_in ?? 'not known'}`, false]);
    return lines;
  }

  // The answer of one of our routes; an error carries the route's own sentence.
  async function ask(path, options) {
    const response = await fetch(path, options);
    const answer = await response.json();
    if (!response.ok) throw new Error(answer.detail);
    return answer;
  }

  // The answers say only whether a contact is stored, so a saved one is never shown again.
  function contactPart() {
    const node = make('div', { id: 'alpha-contact' });
    const state = make('div', { id: 'alpha-contact-state' });
    state.setAttribute('role', 'status');
    const field = make('input');
    field.type = 'text';
    field.autocomplete = 'off';
    field.placeholder = 'Firstname Lastname name@example.com';
    field.setAttribute('aria-label', 'Your contact for the SEC');
    const run = async (options) => {
      try {
        const { sec_contact: set } = await ask('/api/alpha/owner-settings', options);
        state.textContent = `SEC contact: ${set ? 'set' : 'not set'}`;
        return true;
      } catch (error) {
        state.textContent = error.message;
        return false;
      }
    };
    const send = (text) => run({
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ sec_contact: text }),
    });
    const save = button({ text: 'Save' }, async () => {
      // An empty text removes the contact, and only the other button may do that.
      if (!field.value.trim()) state.textContent = 'Type your name and email address first.';
      else if (await send(field.value)) field.value = '';
    });
    node.append(state, field, save, button({ text: 'Remove' }, () => send('')), make('div', {
      className: 'alpha-dim',
      text: 'The SEC asks every program for a name and an email address. It is stored on this Mac ' +
        'and sent to the SEC only.',
    }));
    return { node, refresh: () => run() };
  }

  function systemPart() {
    const node = make('div', { id: 'alpha-system-part' });
    const state = make('div', { id: 'alpha-system' });
    const ran = make('div', { id: 'alpha-ran' });
    ran.setAttribute('role', 'status');
    const starter = (text, action) => {
      const start = button({ text }, async () => {
        start.disabled = true;
        try {
          await ask('/api/alpha/system/run', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ action }),
          });
          ran.textContent = `The ${action} was started.`;
        } catch (error) {
          ran.textContent = error.message;
        }
        start.disabled = false;
      });
      return start;
    };
    const contact = contactPart();
    node.append(state, starter('Scan now', 'scan'), starter('Back up now', 'backup'), ran, contact.node);
    const refresh = async () => {
      contact.refresh();
      try {
        const lines = statusLines(await ask('/api/alpha/system'));
        state.replaceChildren(...lines.map(([text, attention]) => make('div', {
          text: attention ? `⚠ ${text}` : text, className: attention ? 'alpha-mark' : '',
        })));
      } catch (error) {
        state.textContent = error.message;
      }
    };
    return { node, refresh, words: 'system status scan now back up now sec contact' };
  }

  function toolButton(tool, choose) {
    const node = button({ className: 'alpha-tool' }, () => choose(tool));
    node.append(
      make('span', { className: 'alpha-name', text: tool.name }),
      make('span', { text: tool.what }),
      make('span', { className: 'alpha-prompt', text: tool.prompt || 'Opens a page of the terminal.' }),
    );
    return { node, words: `${tool.group} ${tool.name} ${tool.what} ${tool.prompt}`.toLowerCase() };
  }

  // The groups in the order of the list. System is always there and last: it holds the status.
  function drawGroups(place, tools, system, choose) {
    const names = [...new Set(tools.map((tool) => tool.group))].filter((name) => name !== 'System');
    const groups = [...names, 'System'].map((name) => {
      const node = make('section');
      const list = make('div', { className: 'alpha-list' });
      const items = tools.filter((tool) => tool.group === name).map((tool) => toolButton(tool, choose));
      list.append(...items.map((item) => item.node));
      node.append(make('h3', { text: name }));
      if (name === 'System') {
        node.append(system.node);
        items.push(system);
      }
      node.append(list);
      return { node, items };
    });
    place.replaceChildren(...groups.map((group) => group.node));
    return groups;
  }

  function filterGroups(groups, text) {
    const bare = (words) => words.replace(/[\s-]+/g, '');
    const wanted = text.toLowerCase().split(/\s+/).filter(Boolean);
    // "backup" and "back-up" find "Back up now" too.
    const holds = (words, word) => words.includes(word) || (bare(word) && bare(words).includes(bare(word)));
    let any = false;
    for (const { node, items } of groups) {
      for (const item of items) item.node.hidden = !wanted.every((word) => holds(item.words, word));
      node.hidden = items.every((item) => item.node.hidden);
      any = any || !node.hidden;
    }
    return any;
  }

  function panel() {
    // A dialog of the browser: it keeps the keyboard inside and gives the focus back at the end.
    const dialog = make('dialog', { id: 'alpha-panel' });
    dialog.setAttribute('aria-label', 'ALPHA');
    const filter = make('input', { id: 'alpha-filter' });
    filter.type = 'search';
    filter.placeholder = 'Filter the tools';
    filter.setAttribute('aria-label', 'Filter the tools');
    const note = make('div', { id: 'alpha-note' });
    note.setAttribute('role', 'status');
    const place = make('div', { id: 'alpha-groups' });
    const top = make('div', { id: 'alpha-top' });
    top.append(filter, button({ text: 'Close' }, () => dialog.close()));
    dialog.append(top, note, place);

    const system = systemPart();
    let groups = [];
    const choose = (tool) => {
      if (!tool.call.startsWith('page:')) {
        dialog.close();
        fill(tool.prompt);
      } else if (tool.call.startsWith('page:/api/alpha/')) {
        // A page of ours stands in a tab of its own: their page has no place for it.
        window.open(tool.call.slice('page:'.length), '_blank', 'noopener');
        dialog.close();
      } else if (viewOpen(tool.call.slice('page:'.length))) dialog.close(); // `viewOpen` is in app.js
      else note.textContent = `The page ${tool.name} could not be opened in this window.`;
    };
    const open = async () => {
      filter.value = '';
      note.textContent = '';
      groups = drawGroups(place, [], system, choose);
      dialog.showModal();
      filter.focus();
      system.refresh();
      try {
        groups = drawGroups(place, await ask('/api/alpha/tools'), system, choose);
        filterGroups(groups, filter.value);
      } catch (error) {
        note.textContent = `The list of tools could not be read: ${error.message}`;
      }
    };
    filter.addEventListener('input', () => {
      note.textContent = filterGroups(groups, filter.value) ? '' : 'No tool holds these words.';
    });
    dialog.addEventListener('keydown', (event) => {
      if (event.key !== 'Escape') return;
      // Stopped here, or their own Escape would also close what lies under the panel.
      event.preventDefault();
      event.stopPropagation();
      dialog.close();
    });

    const opener = button({ id: 'alpha-open', text: 'ALPHA' }, open);
    opener.title = 'Everything ALPHA can do';
    opener.setAttribute('aria-haspopup', 'dialog');
    $('terminal-theme').before(opener);
    document.head.append(make('style', { text: STYLE }));
    document.body.append(dialog);
  }

  const STARTS = [
    ['Find an idea', 'Help me find a swing idea to test. Offer three from alpha-library, with the source of each.'],
    ['Test a setup', 'I want to test a setup. Ask me for the market and the rule, then show with the Setup Lab what happened after it.'],
    ['What matches today?', 'Which markets match my setup now? Ask me for the rule, then use scan_setup from alpha_terminal.setup_lab and print its text.'],
    ['My ideas', 'Which ideas do I have? First use saved_ideas from alpha_terminal.ideas.saved, then give the last result of each test with read_rows from alpha_terminal.engine.ledger.'],
    ['Carry on', 'Carry on with the last idea I tested: use read_rows from alpha_terminal.engine.ledger, say what we know, and offer the next step.'],
  ];

  function starts() {
    const row = make('div', { id: 'alpha-starts' });
    row.append(...STARTS.map(([text, prompt]) => button({ text }, () => fill(prompt))));
    row.hidden = true;
    const messages = $('air-msgs');
    messages.after(row);
    // Their page draws this welcome in a chat only while the chat has no message.
    new MutationObserver(() => {
      row.hidden = !$('air-welcome');
    }).observe(messages, { childList: true });
  }

  const problems = [];
  for (const part of [assistant, panel, starts]) {
    try {
      part();
    } catch (error) {
      problems.push(`${part.name}: ${error}`);
    }
  }
  if (problems.length) console.warn('ALPHA: a part of our page script did not start:', problems.join('; '));
})();
