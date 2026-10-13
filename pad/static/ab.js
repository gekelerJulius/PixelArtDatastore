let Q = [], cur = null, skipped = [], picks = {};
const $ = s => document.querySelector(s);
const $$ = s => [...document.querySelectorAll(s)];
const DECK = $('#abwrap').dataset.deck;

async function fill() {
  if (Q.length > 1) return;
  const got = await (await fetch('/ab/queue.json?deck=' + DECK + '&n=4&skip=' + skipped.join(','))).json();
  const have = new Set(Q.map(i => i.id));
  Q.push(...got.filter(i => !have.has(i.id)));
}

function render() {
  cur = Q[0]; picks = {};
  if (!cur) { $('#abwrap').innerHTML = '<h3>nothing left to judge</h3>'; return; }
  $('#img').src = cur.src;
  $('#meta').textContent = '#' + cur.id + ' · ' + cur.note;
  for (const r of cur.rows) {
    const el = $('.abrow[data-model="' + r.model + '"]');
    el.querySelector('[data-side="a"]').textContent = r.a;
    el.querySelector('[data-side="b"]').textContent = r.b;
    el.querySelectorAll('[data-bad]').forEach(i => { i.value = 0; });
    el.querySelectorAll('[data-pick]').forEach(b => b.classList.remove('on'));
  }
}

async function save() {
  if (!cur) return;
  const rows = {};
  for (const r of cur.rows) {
    if (!picks[r.model]) { $('.abrow[data-model="' + r.model + '"]').scrollIntoView(); return; }
    const el = $('.abrow[data-model="' + r.model + '"]');
    rows[r.model] = {pick: picks[r.model],
      bad_a: +el.querySelector('[data-bad="a"]').value,
      bad_b: +el.querySelector('[data-bad="b"]').value};
  }
  const id = cur.id;
  Q.shift(); render(); window.scrollTo(0, 0);
  await fetch('/ab/save', {method: 'POST', body: JSON.stringify({deck: DECK, id: id, rows: rows})});
  await fill(); if (!cur) render(); tally();
}

async function tally() {
  const s = await (await fetch('/ab/stats.json?deck=' + DECK)).json();
  $('#bar').textContent = s.judged + ' of ' + s.total + ' judged';
}

document.addEventListener('click', e => {
  const b = e.target.closest('[data-pick]');
  if (b) {
    const row = b.closest('.abrow');
    picks[row.dataset.model] = b.dataset.pick;
    row.querySelectorAll('[data-pick]').forEach(x => x.classList.toggle('on', x === b));
    return;
  }
  if (e.target.closest('#save')) return save();
  if (e.target.closest('[data-act="skip"]')) { skipped.push(cur.id); Q.shift(); render(); fill().then(() => { if (!cur) render(); }); }
});
document.addEventListener('keydown', e => {
  if (e.key === 'Enter' && !e.metaKey && !e.ctrlKey) { e.preventDefault(); save(); }
});
fill().then(() => { render(); tally(); });
