// The box above the table of ideas: a row stays when it holds every word that is typed.
// Why a file of its own: the page is one file without anything from outside, so `page.py` puts this
// text into it, and a Node test runs the same text. It filters as the ALPHA panel does (ui.js).
{
  const box = document.getElementById('filter');
  const note = document.getElementById('note');
  const rows = [...document.querySelectorAll('#ideas tbody tr')].map((node) => ({ node, words: node.textContent.toLowerCase() }));
  box.addEventListener('input', () => {
    const wanted = box.value.toLowerCase().split(/\s+/).filter(Boolean);
    let shown = 0;
    for (const { node, words } of rows) {
      node.hidden = !wanted.every((word) => words.includes(word));
      if (!node.hidden) shown += 1;
    }
    note.textContent = wanted.length ? `${shown} of ${rows.length} ideas` : '';
  });
}
