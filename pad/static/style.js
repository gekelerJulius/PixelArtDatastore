let Q = [], cur = null, skipped = [];
const $ = s => document.querySelector(s);

async function fill() {
  if (Q.length > 2) return;
  const got = await (await fetch('/style/queue.json?n=6&skip=' + skipped.join(','))).json();
  const have = new Set(Q.map(i => i.id));
  Q.push(...got.filter(i => !have.has(i.id)));
}

function render() {
  cur = Q[0];
  if (!cur) { $('#stylewrap').innerHTML = '<h3>nothing left to judge</h3><p class="hint">'
    + 'Deal more with <code>probes/style_triplets.py --draw</code>.</p>'; return; }
  $('#ia').src = cur.a; $('#ib').src = cur.b; $('#ic').src = cur.c;
  // the next card's three, so a keypress never waits on a decode
  if (Q[1]) for (const k of 'abc') new Image().src = Q[1][k];
}

async function save(pick) {
  if (!cur) return;
  const id = cur.id;
  Q.shift(); render();
  await fetch('/style/save', {method: 'POST', body: JSON.stringify({id: id, pick: pick})});
  await fill(); if (!cur) render(); tally();
}

function skip() {
  if (!cur) return;
  skipped.push(cur.id); Q.shift(); render();
  fill().then(() => { if (!cur) render(); });
}

async function tally() {
  const s = await (await fetch('/style/stats.json')).json();
  $('#bar').textContent = s.judged + ' of ' + s.total + ' judged';
}

document.addEventListener('click', e => {
  const b = e.target.closest('[data-pick]');
  if (b) return save(b.dataset.pick);
  if (e.target.closest('[data-act="skip"]')) skip();
});
document.addEventListener('keydown', e => {
  if (e.metaKey || e.ctrlKey || e.altKey) return;
  const k = {b: 'b', c: 'c', n: 'none'}[e.key];
  if (k) save(k); else if (e.key === 's') skip();
});
fill().then(() => { render(); tally(); });
