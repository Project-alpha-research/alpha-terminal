// Our script for the assistant's first choice, loaded before their app.js, which makes that choice
// (see assistant_claude.py). On a page it does not know it changes nothing and says so in the console.
(() => {
  const $ = (id) => document.getElementById(id);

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

    const line = document.createElement('div');
    line.textContent = WARNING;
    line.hidden = true;
    line.setAttribute('role', 'note');
    line.style.cssText = 'flex:none;margin:0 14px;font-size:12px;line-height:1.4;color:var(--text)';
    $('air-composer').before(line);
    new MutationObserver(() => {
      const id = chosen();
      line.hidden = !(id && models.managed(id));
    }).observe(menu, { childList: true });
  }

  try {
    assistant();
  } catch (error) {
    console.warn('ALPHA: the part of our page script for the assistant did not start:', String(error));
  }
})();
