// Our script for the ALPHA panel (its data comes from alpha_panel.py) and the start buttons of an
// empty chat, loaded directly before their app.js (see assistant_claude.py). A part that fails
// leaves the other working and is named in one console warning.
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

  // Their colour variables only, so every theme of theirs fits. The button is sticky because on a
  // narrow window their top bar runs past the right edge and would take the button with it. The last
  // rules are for parts of their page: our button must not break their bar (its names fit on one line
  // from 1,419), text stays in its box, and the line numbers of the IDE hide no message.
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
@media (min-width: 1420px) {
  #topline { gap: 10px; }
  #rail-guide, #rail-data { white-space: nowrap; letter-spacing: .04em; }
}
#md-form { max-width: 100%; box-sizing: border-box; }
#md-location { overflow-wrap: anywhere; }
.ml-hist-name { flex: 0 1 220px; min-width: 60px; }
#news-articles-body { flex-shrink: 0; }
#wsx-err { z-index: 3; }`;

  const JOBS = { terminal: 'Terminal', scan: 'Daily scan', hunt: 'Edge hunt', update: 'Update', line: 'Build line' };
  const WORKING = ['running', 'waiting'];
  const OLD_MS = 20 * 60 * 1000;
  const LOW_DISK_GB = 5;
  const DAY_MS = 24 * 60 * 60 * 1000;
  const AGAIN_MS = 3000; // between two looks at a job that runs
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
    // An update empties the day, because new code may write other tables; that is no fault.
    if (status.last_scan_day === null) {
      lines.push(['Last day scanned: none since the last update; it runs by itself', false]);
    } else lines.push([`Last day scanned: ${status.last_scan_day ?? 'not known'}`,
      oldWork(Date.parse(status.last_scan_day) + DAY_MS)]); // a day is as old as its end
    lines.push([`Last backup: ${minute(status.last_backup)}`, oldWork(Date.parse(status.last_backup))]);
    for (const [action, { state, lines: said }] of Object.entries(status.started ?? {})) {
      const failed = state === 'failed', it = `The ${action} you started`;
      if (state === 'running') lines.push([`${it} is running.`, false]);
      else {
        lines.push([`${it} ${failed ? 'did not finish' : 'has ended'}. It said${said.length ? ':' : ' nothing.'}`, failed],
          ...said.map((line) => [line, false]));
      }
    }
    const disk = status.free_disk_gb;
    if (typeof disk !== 'number') lines.push(['Free disk space: not known', false]);
    else lines.push([`Free disk space: ${disk} GB`, disk < LOW_DISK_GB]);
    lines.push([`Version: ${status.version ?? 'not known'}`, false]);
    lines.push([`Newest version taken in: ${status.version_taken_in ?? 'not known'}`, false]);
    return lines;
  }

  // The answer of one of our routes, sent `body` when there is one; an error carries its own sentence.
  async function ask(path, body) {
    const response = await fetch(path, body && {
      method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body),
    });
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
    const run = async (body) => {
      try {
        const { sec_contact: set } = await ask('/api/alpha/owner-settings', body);
        state.textContent = `SEC contact: ${set ? 'set' : 'not set'}`;
        return true;
      } catch (error) {
        state.textContent = error.message;
        return false;
      }
    };
    const send = (text) => run({ sec_contact: text });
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

  function systemPart(dialog) {
    const node = make('div', { id: 'alpha-system-part' });
    const state = make('div', { id: 'alpha-system' });
    const ran = make('div', { id: 'alpha-ran' });
    ran.setAttribute('role', 'status');
    // The jobs as last read, the job that `ran` speaks of, and the number of the newest reading.
    let started = {}, named = '', newest = 0;
    const runs = (action) => started[action]?.state === 'running';
    const read = async () => {
      if (!dialog.open) return;
      const mine = ++newest; // an older reading, or its wait, counts no more
      try {
        const status = await ask('/api/alpha/system');
        if (mine !== newest) return;
        const now = status.started ?? {};
        if (runs(named) && now[named] && now[named].state !== 'running') ran.textContent = '';
        started = now;
        state.replaceChildren(...statusLines(status).map(([text, attention]) => make('div', {
          text: attention ? `⚠ ${text}` : text, className: attention ? 'alpha-mark' : '',
        })));
      } catch (error) {
        if (mine !== newest) return;
        state.textContent = error.message;
      }
      if (Object.keys(started).some(runs)) setTimeout(() => mine === newest && read(), AGAIN_MS);
    };
    const starter = (text, action) => {
      const start = button({ text }, async () => {
        start.disabled = true;
        try {
          await ask('/api/alpha/system/run', { action });
          started[action] = { state: 'running' };
          ran.textContent = `The ${action} was started.`;
        } catch (error) {
          ran.textContent = error.message;
        }
        named = action;
        start.disabled = false;
        read();
      });
      return start;
    };
    const contact = contactPart();
    node.append(state, starter('Scan now', 'scan'), starter('Back up now', 'backup'), ran, contact.node);
    const refresh = () => {
      ran.textContent = '';
      contact.refresh();
      read();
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

    const system = systemPart(dialog);
    // Without the whole list nobody can say that no tool holds the words.
    let groups = [], whole = false, newest = 0;
    const look = () => {
      const any = filterGroups(groups, filter.value);
      if (whole) note.textContent = any ? '' : 'No tool holds these words.';
    };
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
      const mine = ++newest; // the answer for an older opening counts no more
      whole = false;
      filter.value = '';
      note.textContent = '';
      groups = drawGroups(place, [], system, choose);
      dialog.showModal();
      filter.focus();
      system.refresh();
      try {
        const tools = await ask('/api/alpha/tools');
        if (mine !== newest) return;
        groups = drawGroups(place, tools, system, choose);
        whole = true;
        look();
      } catch (error) {
        if (mine !== newest) return;
        note.textContent = `The list of tools could not be read: ${error.message}`;
      }
    };
    filter.addEventListener('input', look);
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
  for (const part of [panel, starts]) {
    try {
      part();
    } catch (error) {
      problems.push(`${part.name}: ${error}`);
    }
  }
  if (problems.length) console.warn('ALPHA: a part of our page script did not start:', problems.join('; '));
})();
