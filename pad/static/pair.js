let Q = [], cur = null, skipped = [], sess = 0, t0 = 0, pre = [new Image(), new Image()];
const $ = s => document.querySelector(s);
const esc = t => t.replace(/[&<>]/g, c => ({'&': '&amp;', '<': '&lt;', '>': '&gt;'}[c]));
const toast = m => { const t = $('#toast'); t.textContent = m; t.classList.add('on');
  clearTimeout(t._h); t._h = setTimeout(() => t.classList.remove('on'), 1600); };

async function fill() {
  if (Q.length > 2) return;
  const r = await fetch('/pairs/queue.json?draw=' + DRAW + '&n=8&skip='
    + encodeURIComponent(skipped.join('~')));
  const got = await r.json();
  const have = new Set(Q.map(i => i.key));
  Q.push(...got.filter(i => !have.has(i.key)));
}

function render() {
  cur = Q[0];
  if (!cur) { $('#pairwrap').innerHTML = '<h3>queue empty</h3><p class="hint">'
    + 'Every pair near the boundary has a verdict. Widen PAIR_N in browse.py '
    + 'for more.</p>'; return; }
  $('#ia').src = cur.srca; $('#ib').src = cur.srcb;
  // more of the same author under each side: a merge card asks about two
  // accounts, and one drawing apiece is a thin sample of either
  for (const [el, more] of [['#ma', cur.more_a], ['#mb', cur.more_b]])
    $(el).innerHTML = (more || []).map(u => '<img src="' + u + '">').join('');
  if (cur.note !== undefined) {
    $('#meta').innerHTML = '#' + cur.a + ' vs #' + cur.b;
    $('#auto').innerHTML = esc(cur.note);
    if (Q[1]) { pre[0].src = Q[1].srca; pre[1].src = Q[1].srcb; }
    return;
  }
  const side = cur.side === 'kept'
    ? '<b>both kept</b>' + (cur.cos != null ? ' &middot; cos ' + cur.cos.toFixed(6) : '')
    : '<b>right one was retired</b> as a duplicate of the left';
  $('#meta').innerHTML = side + ' &middot; ' + (cur.a ? '#' + cur.a : 'no id')
    + ' vs ' + (cur.b ? '#' + cur.b : 'no id');
  // what the exact test already knows. It is shown, not hidden, on purpose:
  // the labels are here to score it, and a reviewer who cannot see its answer
  // cannot tell you it is wrong.
  $('#auto').innerHTML = cur.auto
    ? 'the exact test says <b>' + esc(cur.auto) + '</b> &mdash; a proof, so '
      + 'disagreeing with it is reporting a bug'
    : 'no exact answer: ' + (cur.dpix === null ? 'different canvas'
      : (100 * cur.dpix).toFixed(1) + '% of pixels differ, '
        + (100 * cur.dalpha).toFixed(1) + '% of the silhouette');
  document.querySelectorAll('[data-kind]').forEach(
    b => b.classList.toggle('hint-auto', b.dataset.kind === cur.auto));
  if (Q[1]) { pre[0].src = Q[1].srca; pre[1].src = Q[1].srcb; }
}

async function commit(kind) {
  if (!cur) return;
  const body = { key: cur.key, kind: kind, auto: cur.auto, draw: DRAW };
  Q.shift(); sess++; t0 = t0 || Date.now();
  render();
  await fetch('/pairs/save', { method: 'POST', body: JSON.stringify(body) });
  fill(); tally();
}

async function tally() {
  const s = await (await fetch('/pairs/stats.json?draw=' + DRAW)).json();
  const rate = t0 ? (sess / ((Date.now() - t0) / 60000)).toFixed(1) : '–';
  if (DRAW === 'hand') {
    // counts only: how the answers split is the measurement, and it is scored
    // against labels this page never sees (probes/author_hand.py)
    $('#bar').textContent = sess + ' this session · ' + rate + '/min · '
      + s.n + ' of ' + s.total + ' cards';
    $('#goal').textContent = Object.entries(s.hand).map(e => e[0] + ' ' + e[1]).join(' · ');
    return;
  }
  $('#bar').textContent = sess + ' this session · ' + rate + '/min · '
    + s.n.toLocaleString() + ' pairs judged';
  const cell = {};
  s.cells.forEach(c => cell[c.auto + '|' + c.said] = c.n);
  const head = '<tr><th>the test said</th>'
    + s.kinds.map(k => '<th>' + k + '</th>').join('')
    + '<th>agrees</th><th>at worst</th><th>cards left</th></tr>';
  $('#matrix').innerHTML = head + s.prec.map(p =>
    '<tr><td>' + esc(p.auto) + '</td>'
    + s.kinds.map(k => '<td class="n">' + (cell[p.auto + '|' + k] || '') + '</td>').join('')
    + '<td class="n">' + (p.prec === null ? '–' : p.prec.toFixed(3))
    + ' <span class="sub">n=' + p.n + '</span></td>'
    // the bound is the number the bar is read off, so it is the one that
    // carries the state: `ok` once the class is measured, plain while it is not
    + '<td class="n' + (p.low !== null && p.low >= s.bar ? ' ok' : '') + '">'
    + (p.low === null ? '–' : p.low.toFixed(3)) + '</td>'
    + '<td class="n">' + (p.left === null ? '–'
        : p.left === 0 ? 'done' : p.left) + '</td></tr>').join('');
  // "am I done yet", above the deck, for the classes that can be wrong. A
  // reviewer should not have to open the matrix and do a binomial in their head
  // to find out whether this session is worth another ten minutes. Every
  // unproved class, not the worst one: the deck serves whatever comes next and
  // a reviewer cannot pick a relation, so naming only one is a target nobody
  // can aim at - and it would always be whichever class is rarest.
  const todo = s.prec.filter(p => p.left !== null && p.left > 0)
                     .sort((a, b) => a.left - b.left);
  $('#goal').innerHTML = todo.length
    ? 'to prove ' + s.bar + ': ' + todo.map(p => esc(p.auto) + ' <b>+'
        + p.left + '</b> <span class="sub">(' + p.low.toFixed(3) + ' now)</span>'
      ).join(' \u00b7 ')
    : (s.prec.some(p => p.left === 0)
        ? 'every proved relation clears ' + s.bar
        : 'no proved relation judged yet');
  $('#calnote').innerHTML = s.cal.note || '';
  // entry 16's own number, on the uniform draw only: the boundary deck is a
  // sample of where the threshold is weakest and quoting a corpus-wide rate
  // off it is the mistake this second draw exists to avoid
  const a = s.audit;
  $('#audit').innerHTML = DRAW !== 'uniform' ? '' : (a.n < 20
    ? 'the audit needs about 80 cards for a rate as tight as the boundary one: '
      + '<b>' + a.n + '</b> so far'
    : 'of ' + a.n + ' uniformly drawn retirements, <b>'
      + (100 * a.notcopy.rate).toFixed(0) + '%</b> not a copy ['
      + (100 * a.notcopy.lo).toFixed(0) + ', ' + (100 * a.notcopy.hi).toFixed(0)
      + '] and <b>' + (100 * a.notdupe.rate).toFixed(0)
      + '%</b> not a duplicate at all [' + (100 * a.notdupe.lo).toFixed(0) + ', '
      + (100 * a.notdupe.hi).toFixed(0) + '] &mdash; against 17% and 12% at the '
      + 'boundary (§ 14bk)');
}

async function rejectBoth() {
  if (!cur) return;
  const ids = [cur.a, cur.b].filter(x => x);   // a retired side has no id
  const body = { key: cur.key, kind: 'reject', ids: ids };
  skipped.push(cur.key); Q.shift(); render();
  await fetch('/pairs/save', { method: 'POST', body: JSON.stringify(body) });
  toast('retired ' + ids.map(i => '#' + i).join(' + ')
        + ' \u2014 `pad restore --reason manual_review` reverses it');
  fill();
}

// Entry 16 part 2: one star a card. A tap marks a member as a different image;
// everything left untapped is the seed's drawing, so the common answer - all
// of them are - is one key press.
function renderGroup() {
  cur = Q[0];
  if (!cur) { $('#pairwrap').innerHTML = '<h3>queue empty</h3>'; return; }
  $('#meta').innerHTML = '<b>#' + cur.seed + '</b> (first, outlined) and '
    + cur.members.length + ' suspected of copying it';
  const cell = (m, i) => '<figure data-i="' + i + '"><img src="' + m.src + '">'
    + '<figcaption class="sub">#' + m.id + (m.cos != null ? ' · ' + m.cos.toFixed(4) : '')
    + (m.auto ? ' · <b>' + esc(m.auto) + '</b>' : '') + '</figcaption></figure>';
  $('#grid').innerHTML = '<figure class="seed"><img src="' + cur.src + '">'
    + '<figcaption class="sub">#' + cur.seed + '</figcaption></figure>'
    + cur.members.map(cell).join('');
}

async function saveGroup() {
  if (!cur) return;
  const odd = new Set([...document.querySelectorAll('#grid .odd')].map(f => +f.dataset.i));
  const body = { draw: 'groups', seed: cur.seed,
    members: cur.members.map((m, i) => ({ id: m.id, auto: m.auto, odd: odd.has(i) })) };
  Q.shift(); sess++; t0 = t0 || Date.now(); renderGroup();
  await fetch('/pairs/save', { method: 'POST', body: JSON.stringify(body) });
  fill(); tallyGroup();
}

async function tallyGroup() {
  const s = await (await fetch('/pairs/stats.json?draw=groups')).json();
  const rate = t0 ? (sess / ((Date.now() - t0) / 60000)).toFixed(1) : '–';
  $('#bar').textContent = sess + ' groups this session · ' + rate + '/min · '
    + s.groups.toLocaleString() + ' frame groups · cut ' + s.cut;
  $('#ladder').innerHTML = '<tr><th>cut</th><th>edges held</th><th>judged</th>'
    + '<th>same</th><th>95%</th><th></th></tr>' + s.ladder.map(r =>
    '<tr><td>' + r.cut + '</td><td class="n">' + r.edges.toLocaleString() + '</td>'
    + '<td class="n">' + r.n + '</td><td class="n">' + r.same + '</td>'
    + '<td class="n">' + (r.lo === null ? '–' : r.lo.toFixed(3) + '–' + r.hi.toFixed(3))
    + '</td><td>' + (Math.abs(r.cut - s.cut) < 1e-9 ? '<b>in force</b>'
      : '<button data-cut="' + r.cut + '">set</button>') + '</td></tr>').join('');
}

if (DRAW === 'groups') {
  document.addEventListener('click', async e => {
    const f = e.target.closest('#grid figure[data-i]');
    if (f) return f.classList.toggle('odd');
    if (e.target.closest('[data-act="save"]')) return saveGroup();
    if (e.target.closest('[data-act="skip"]') && cur) {
      skipped.push(cur.key); Q.shift(); renderGroup(); return fill(); }
    const c = e.target.closest('[data-cut]');
    if (c) {
      await fetch('/pairs/save', { method: 'POST',
        body: JSON.stringify({ draw: 'groups', kind: 'cut', cut: +c.dataset.cut }) });
      toast('cut set to ' + c.dataset.cut + ' - no row moved');
      Q = []; await fill(); renderGroup(); tallyGroup();
    }
  });
  document.addEventListener('keydown', e => {
    if (e.metaKey || e.ctrlKey || e.altKey) return;
    if (e.key === 'Enter') { e.preventDefault(); return saveGroup(); }
    if (e.key === 's' && cur) { skipped.push(cur.key); Q.shift(); renderGroup(); fill(); }
  });
  fill().then(() => { renderGroup(); tallyGroup(); });
} else {

const KEYS = {};      // each button names its own key, so a draw brings its own
document.querySelectorAll('[data-kind]').forEach(b => KEYS[b.dataset.k] = b.dataset.kind);
document.addEventListener('click', e => {
  const b = e.target.closest('[data-kind]');
  if (b) { e.preventDefault(); return commit(b.dataset.kind); }
  const s = e.target.closest('[data-act="skip"]');
  if (s) { e.preventDefault(); skipped.push(cur.key); Q.shift(); render(); fill(); }
  const x = e.target.closest('[data-act="reject"]');
  if (x) { e.preventDefault(); return rejectBoth(); }
});
document.addEventListener('keydown', e => {
  if (e.metaKey || e.ctrlKey || e.altKey) return;
  if (KEYS[e.key]) { e.preventDefault(); return commit(KEYS[e.key]); }
  if (e.key === 's') { skipped.push(cur.key); Q.shift(); render(); fill(); }
  // shift+X, not x: the other keys here are one keystroke away from each other
  // and this is the only one that moves a file.
  if (e.key === 'X') { e.preventDefault(); return rejectBoth(); }
});
fill().then(() => { render(); tally(); });
}
