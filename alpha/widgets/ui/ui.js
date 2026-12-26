// Our one script in their page, loaded directly before their app.js (see assistant_claude.py).
// Why: their page always starts on an assistant that runs on LSE's servers, which never reaches
// ALPHA's engine or ledger. app.js keeps the chosen assistant to itself, so we work through the two
// calls it makes for its first choice and the row its model menu marks as chosen.
(() => {
  try {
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
    let claude = false;
    const refresh = models.refreshCatalogue;
    const theirs = models.defaultManaged;
    models.refreshCatalogue = async (...args) => {
      claude = await signedIn;
      return refresh(...args);
    };
    models.defaultManaged = () => (claude ? 'claude' : theirs());

    const menu = document.getElementById('air-picker-menu');
    const line = document.createElement('div');
    line.textContent = WARNING;
    line.hidden = true;
    line.setAttribute('role', 'note');
    line.style.cssText = 'flex:none;margin:0 14px;font-size:12px;line-height:1.4;color:var(--text)';
    document.getElementById('air-composer').before(line);
    new MutationObserver(() => {
      const id = menu.querySelector('[aria-current][data-provider]')?.dataset.provider;
      line.hidden = !(id && models.managed(id));
    }).observe(menu, { childList: true });
  } catch (error) {
    console.warn('ALPHA: our page script did not start:', String(error));
  }
})();
