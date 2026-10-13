// One card is one question about one image: a caption to confirm, a tag to
// confirm, or the class chips. The rest of what is known about that image goes
// aside into `later` and is spliced back a few cards on, so an image is seen
// several times being asked something different. Twelve decisions on one card
// is what made a session cost more attention than it was worth.
// Every image a card was answered on this session. commit() drops the card
// before its save lands, so a fill() answered in that window re-dealt it: the
// server had not marked it judged yet, and it was in neither Q nor `later`.
// 63 of 811 readgate answers were such repeats (2026-09-28). Undo re-queues
// the card itself, so nothing that belongs back is kept out by this.
const gone = new Set();
let Q = [], later = [], cur = null, skipped = [], last = null,
    sess = 0, streak = 0, t0 = 0, pre = {};
// What `suspects.pending` counts, refreshed by tally(). It starts at 0 rather
// than unknown on purpose: the first render happens before any stats have
// arrived, so the empty state must read as "done" until something says
// otherwise, and tally() re-renders it when the two disagree.
let PENDING = 0;
// `p` on a keep-or-reject card is one press again. It used to open a second
// chip row asking which of nine media it was; the medium question is one
// dimension now (medium.VALUES), so "not pixel art" is the whole answer and a
// follow-up chip would ask nothing.
// which queue this page is working: 'subject' is the ruler entry 14 grows,
// 'notpix' is entry 13's review band. One view, because the keystrokes are
// the same ones and the phone is the same phone.
const QMODE = new URLSearchParams(location.search).get('q') || 'deck';
// Which sub-deck *this card* came from. Under the one unified deck (DECKS) the
// page no longer has one question: the server tags every item with the deck
// that drew it, and everything that used to branch on QMODE asks the card
// instead. A `?q=` page has no tags and falls back to the url, unchanged.
const M = c => (c && (c.deck || (c.it && c.it.deck))) || QMODE;
// entry 12's deck answers the same chips under its own prefix: its tags reach
// below the stage's cut and must not pool with the shipped tags' precision.
// Entry 101's chips are nouns, not wd tags at all. Per card, because under the
// one deck the page's `?q=` does not say which deck a card came from.
const TAGP = c => ({ tagconf: 'tagc:', content: 'noun:', parts: 'part:' })[M(c)] || 'tag:';

const $ = s => document.querySelector(s);
// A card's identity. A multi-image card (hand, style, pair) shares its images
// with other cards, so the server names it by `key`; every other card is its id.
const K = it => it.key || it.id;
// the cards that show several images and ask one thing about them
const MULTI = ['hand', 'style', 'pair', 'ab'];
// which file the deck shows. The stages all read the cleaned image, so that is
// the default - but a repair that invented a palette is only visible against
// the original, and reaching it used to mean editing the url.
let useClean = true;
// ...except on a card of what the gate retired: those are mostly purged of
// their cleaned file, so the toggle would show a purged one differently from
// the rest. A re-ask is only drawn where the cleaned file still exists.
// ...and a background card is one picture of two halves, the image and the
// detector's (or ToonOut's) answer struck through, drawn by the server at one
// integer scale. A bg card shows the image alone until it is called canvas:
// with the strike in view, a strike across a sky read as WRONG and not as a
// scene - a sprite on sky over a ground strip was answered both ways.
const shotSrc = it => (it.deck || QMODE) === 'bg' && !it.canvas ? '/f/' + it.id + '?clean=1'
  : ['objp', 'objj'].includes(it.deck || QMODE) ? '/' + (it.deck || QMODE) + '/' + it.id + '/' + it.bg.key + '.png'
  : ['bg', 'fg', 'obj', 'objb'].includes(it.deck || QMODE) ? '/' + (it.deck || QMODE) + '/' + it.id + '.png'
  : (it.deck || QMODE) === 'parts' ? '/part/' + it.id + '.png'
  : '/f/' + it.id + (useClean && (it.deck || QMODE) !== 'readgate' ? '?clean=1' : '');
// #shot is a div with a background, not an <img>, and that is the whole fix for
// the loupe on Android Firefox: Gecko's long-tap menu is attached to the image
// element itself and honours neither `contextmenu` preventDefault nor
// `-webkit-touch-callout`, so it opened over the loupe every time. A background
// has no such affordance on any browser. The `<img>` survives off-screen, to
// prefetch and to report the natural size `drawn()` needs.
const CHK = 'repeating-conic-gradient(var(--chk1) 0 25%, var(--chk2) 0 50%)';
let nat = { w: 1, h: 1 };
const shotImg = new Image();
shotImg.onload = () => { nat = { w: shotImg.naturalWidth, h: shotImg.naturalHeight }; };
function setShot(src) {
  shotImg.src = src || '';
  $('#shot').style.backgroundImage = (src ? 'url("' + src + '"), ' : 'none, ') + CHK;
}
// A multi-image card draws each image as its own `.cell` inside #shot, a
// background like #shot itself and for the same reason (the long-tap menu).
// Each keeps an <img> for its natural size, which the loupe maps through.
// `more` is an artist's other images, a strip under the side they belong to.
function cells(imgs, kind) {
  const shot = $('#shot');
  shot.className = imgs ? 'multi ' + kind : '';
  shot.textContent = '';
  if (!imgs) return;
  const cell = (src, tag) => {
    const d = document.createElement('div'), im = new Image();
    if (!useClean) src = src.replace('?clean=1', '');
    d.className = 'cell'; d._img = im; im.src = src;
    d.style.backgroundImage = 'url("' + src + '"), ' + CHK;
    if (tag) d.dataset.tag = tag;
    return d;
  };
  imgs.forEach(m => {
    if (!(m.more && m.more.length)) return shot.appendChild(cell(m.src, m.tag));
    const side = document.createElement('div'), strip = document.createElement('div');
    side.className = 'side'; strip.className = 'strip';
    m.more.forEach(u => strip.appendChild(cell(u)));
    side.append(cell(m.src, m.tag), strip);
    shot.appendChild(side);
  });
}
const esc = t => t.replace(/[&<>]/g, c => ({'&': '&amp;', '<': '&lt;', '>': '&gt;'}[c]));
const toast = m => { const t = $('#toast'); t.textContent = m; t.classList.add('on');
                     clearTimeout(t._h); t._h = setTimeout(() => t.classList.remove('on'), 1600); };
const shuffle = a => a.sort(() => Math.random() - 0.5);

// Every question this image still has no verdict for. `answered` is what the
// server already holds, so a repeat never asks the same thing twice - not even
// across sessions, which is what lets the queue hand back a part-judged image.
function questions(it) {
  const a = it.answered, judged = p => p.models.some(m => m in a);
  const QM = it.deck || QMODE;
  // the notpix band asks one thing only: see label_save, a caption verdict
  // drawn worst-score-first would poison the subject ruler.
  if (QM === 'notpix' || QM === 'medium' || QM === 'gate' || QM === 'random')
    return [{ it: it, kind: 'medium' }];
  // entry 35's deck asks one thing: keep this, or reject it like the one beside it
  if (QM === 'rejectlike')
    return it.like ? [{ it: it, kind: 'junk' }] : [];
  // the preference deck: one image, one score, nothing else on the card
  if (QM === 'pref' || QM === 'prefhi' || QM === 'readgate') return [{ it: it, kind: 'pref' }];
  // the suspects deck asks the same, with no reject beside it: the rules it
  // calibrates never see one either, and a reference image primes the answer
  if (QM === 'suspects' || QM === 'holdout')
    return [{ it: it, kind: 'junk' }];
  if (QM === 'bg' || QM === 'fg' || QM === 'obj' || MULTI.includes(QM)) return [{ it: it, kind: QM }];
  // a second model's cut asks the obj question of a card graded right once
  if (QM === 'objb') return [{ it: it, kind: 'obj' }];
  if (QM === 'objp' || QM === 'objj') return [{ it: it, kind: QM }];
  // an override card asks exactly what the list named about this image, and
  // nothing else - that is the whole point of naming it.
  if (QM === 'attrs' && it.task && it.task.length) {
    const left = it.task.filter(a => !(a in it.attrs));
    if (left.length) return left.map(a => ({ it: it, kind: 'attr', attr: a }));
  }
  // under a focus the deck asks one attribute and nothing else - that is what
  // "label only edges for a while" means, and the draw behind it only serves
  // rows missing that answer. The fallback is not decoration: when a target is
  // met mid-session the server drops the focus and starts sending joint-draw
  // rows, and a card asking a question this image already answered is a card
  // with nothing on it.
  if (QM === 'attrs' && FOCUS && !(FOCUS in it.attrs)
      && !it.settled.includes(FOCUS))
    return [{ it: it, kind: 'attr', attr: FOCUS }];
  // one card per attribute this image has no answer for. Shuffled so a session
  // is not four passes of the same question - the eye calibrates to a repeated
  // question and starts answering the last card rather than this image.
  if (QM === 'attrs')
    return shuffle(Object.keys(ASKED)
                     .filter(a => !(a in it.attrs) && !it.settled.includes(a)))
             .map(a => ({ it: it, kind: 'attr', attr: a }));
  // the tags deck asks tags and nothing else: it is a different draw from the
  // subject ruler (no three-caption requirement), so a caption verdict
  // collected here would not pool with it.
  // ...and a content image the witnesses agree on no noun for asks once for
  // a typed noun too (`name`, set by the server), until any noun outside the
  // chips is written - the only thing that card ever writes.
  if (QM === 'tags' || QM === 'tagconf' || QM === 'content' || QM === 'parts')
    return shuffle(it.tags.filter(t => !(TAGP(it) + t in a))
             .map(t => ({ it: it, kind: 'tag', t: t }))
             .concat(it.name && !Object.keys(a).some(k => k.startsWith('noun:')
                                                    && !it.tags.includes(k.slice(5)))
                     ? [{ it: it, kind: 'name' }] : []));
  // the fourth question, and the only one that is typed: every proposal about
  // this image has been called wrong, so nothing on it says what it is. It is
  // asked *after* the caption cards, never instead of them - a subject typed
  // while some proposal is still unjudged is a guess about what the rest said.
  const allwrong = it.props.length && it.props.every(p => judged(p)
                     && p.models.every(m => a[m] === 0));
  const qs = shuffle([].concat(
    it.medium ? [] : [{ kind: 'medium' }],
    it.props.filter(p => !judged(p)).map(p => ({ kind: 'caption', p: p })),
    it.tags.filter(t => !('tag:' + t in a)).map(t => ({ kind: 'tag', t: t })),
    allwrong && !it.gt ? [{ kind: 'subject' }] : []));
  return qs.map(x => Object.assign({ it: it }, x));
}

// Topped up by every card held, not by Q alone, and with the held images sent
// as `skip`: a content image is eight chips, so the server kept handing back
// the twelve already in hand, `have` dropped them all, and the deck read
// "queue empty" for a few seconds at the end of every batch until the last
// chip's save let a fresh draw through. One fill at a time, or two in flight
// deal the same image twice.
let filling = null;
function fill() { return filling = filling || _fill().finally(() => { filling = null; }); }
// The fetch alone is skipped while the hand is full: returning before the
// splice below stranded `later` - Q drained to "queue empty" with forty-odd
// chips parked, every ~5 images, until a reload (2026-10-01).
async function _fill() {
  if (Q.length + later.length <= 12) {
    const held = new Set(Q.concat(later).map(c => K(c.it)));
    const r = await fetch('/label/queue.json?n=12&q=' + QMODE + '&focus='
                          + encodeURIComponent(FOCUS || '') + '&until='
                          + encodeURIComponent(UNTIL)
                          + '&skip=' + skipped.concat([...held]).join(','));
    const have = new Set(Q.concat(later).map(c => K(c.it)).concat([...gone]));
    for (const it of await r.json()) {
      if (have.has(K(it))) continue;
      const qs = questions(it);
      if (qs.length) Q.push(qs.shift());
      later.push(...qs);
    }
  }
  // the repeats, mixed into the deck rather than queued behind every new image
  // - but only once `later` is genuinely backed up. Splicing them in eagerly
  // put the same image back four or five cards on, which reads as a queue
  // stuck on one image however different the question is.
  // ...or whenever Q has run short, whatever `later` holds. With four cards an
  // image, twelve images is 12 in Q and 36 in `later` - under the 40 - so the
  // deck used to read "queue empty" with 36 cards parked and only a reload got
  // them back. `have` keeps fill() from fetching those images again, so nothing
  // else was ever going to move them.
  while (later.length && (later.length > 40 || Q.length < 4))
    Q.splice(1 + Math.floor(Math.random() * Q.length), 0,
             later.splice(Math.floor(Math.random() * later.length), 1)[0]);
  // render() is what reads Q[0], and commit() calls it *before* awaiting the
  // save - so a queue that drained to empty while a fetch was in flight showed
  // "queue empty" over a full deck, and stayed there until a reload.
  if (!cur && Q.length) render();
}

// label, the thing being asked about, who proposed it
const ASK = {
  caption: c => ['does this describe the image?',
                 '&ldquo;' + esc(c.p.text) + '&rdquo;', c.p.models.join(' &middot; ')],
  // a content chip names no source: which scorer proposed it is what is on trial
  tag: c => M(c) === 'content'
    ? ['is this in the image?', esc(c.t) + '?', '']
    // entry 119: the right half is one part cut out of the left; which of the
    // three namers said it is what is on trial, so no source here either
    : M(c) === 'parts' ? ['is this what the cut-out part shows?', esc(c.t) + '?', '']
    : ['is this tag right?', esc(c.t) + '?', 'wd-tagger'],
  medium: c => ['what is this image?', '', ''],
  attr: c => [ASKED[c.attr][0], '', c.attr],
  // the reject it resembles, beside the question: "junk like *that*?" is a
  // judgement a person makes in a glance, "junk?" in the abstract is not
  // A suspects card has no `like`, on purpose (see questions()).
  junk: c => c.it.like
    ? ['keep this image?',
       '<img class="likeref" alt="" src="' + c.it.like.src + '">',
       'reject moves it out &middot; above, the manual reject it sits closest to'
       + ' &middot; cos ' + c.it.like.cos.toFixed(3)]
    : M(c) === 'again'
    ? ['keep this image?', '', 'reject is recorded; nothing moves']
    : ['keep this image?', '', 'reject moves it out of the corpus &middot; u puts it back'],
  pref: c => ['how much do you want more like this?', '',
              '1 trash (rejects it) &middot; 3 fine &middot; 5 favourite &middot; '
              + '<b>p</b> not pixel art'],
  bg: c => !c.it.canvas
    ? ['a scene, or a drawing on a plain canvas?', '',
       'scene: a sky, ground, sea or room that would be lost if it turned '
       + 'transparent &middot; canvas: a fill (flat, dithered, framed) behind it']
    : [c.it.bg && c.it.bg.kind === 'none'
         ? 'no background: is that right?'
         : 'is exactly the struck-through part background?', '',
       (c.it.bg ? esc(c.it.bg.kind + (c.it.bg.colour ? ' ' + c.it.bg.colour : '')
                      + ' · ' + Math.round(c.it.bg.frac * 100) + '% of the canvas') : '')],
  fg: c => ['is exactly the struck-through part behind the main subject?', '',
            (c.it.bg ? esc(Math.round(c.it.bg.frac * 100) + '% struck · ') : '')
            + 'kept ground, shadow, or a drawn moon/window/halo is fine &middot; every clear subject kept '
            + '&middot; a scene is graded too &middot; <b>b</b> only when no mask could be right'],
  obj: c => ['is each coloured piece one object?', '',
             (c.it.bg ? esc(c.it.bg.n + ' piece' + (c.it.bg.n === 1 ? '' : 's') + ' · ' + c.it.bg.source + ' mask · ') : '')
             + 'attached (worn, held, ridden) belongs to its bearer &middot; parts are never graded'],
  objj: c => ['tap three times inside each part', '',
              (c.it.bg && c.it.bg.of > 1 ? esc('object ' + c.it.bg.key + ' of ' + c.it.bg.of + ' · ') : '')
              + 'three taps make a part &middot; <b>a</b> tries another cut of the same taps &middot; <b>j</b>oin makes two parts one &middot; '
              + '<b>z</b>oom &middot; ba<b>d</b> greys a wrong outline &middot; <b>x</b> starts over'],
  objp: c => ['how do the orange and the blue piece relate?', '',
              'the rest of the image is dimmed &middot; judge the two pieces, not the cut around them'],
  name: c => ['name a thing in this image', '',
              'one noun, or a few with commas &middot; the captioners disagree on it'],
  subject: c => ['every caption here was wrong &mdash; what is it?', '',
                 'a few words; this becomes the ground truth a future '
                 + 'captioner is scored against'],
  // the three comparisons: the question is the whole card, the note says what
  // to look at, because each asks for one property and the eye goes to another
  hand: c => ['did one artist draw both?', '',
              'judge the hand, not the subject: line, shading, palette habits, proportions'],
  style: c => ['which is closer in style to A?', '',
               'the hand, not the subject: palette, outline, shading, proportions'
               + ' &middot; NEITHER when both are far from A'],
  // blind: the server deals the arms to A and B per card and keeps the key
  ab: c => ['which text describes what is drawn better?', '',
            '<b>A</b> ' + esc(c.it.ta) + '<br><br><b>B</b> ' + esc(c.it.tb)],
  pair: c => ['the same drawing?', '',
              'SAME: a copy, another frame, pose or recolour of it &middot; '
              + 'DIFFERENT: another character or object, however alike'],
};

// the two questions answered by yes or no; the other two carry their own answer
const isYesNo = c => c && (c.kind === 'caption' || c.kind === 'tag'
                           || c.kind === 'junk');

// ------------------------------------------------------------- the answers
// Every card kind's answers, as rows under the image: the first row is the
// decision and as big as the screen allows, a second row holds the rarer
// answers smaller. The deck serves a run of one kind (browse_label.RUN) and
// announces the switch, so a layout is re-read once per thirty cards and can
// be the one this question wants. `key` is the keystroke and the button face
// prints it, so the two input methods cannot drift apart. Left and right are
// the swipe's: yes, keep and pixel art sit where a swipe right would send them,
// except the caption card's NO, which has always been on the left.
const BTN = (face, key, cls, val, act) => ({ face, key, cls, val, act });
// a NUL would not survive the data-class attribute; no deck answers this
const CANVAS = '(canvas)';

function layout(c) {
  if (c.kind === 'medium') return [
    [BTN('PIXEL ART', 'y', 'good', MEDV.pixel), BTN('NOT PIXEL ART', 'n', 'bad', MEDV.notpix)],
    [BTN('true pixel art', 't', 'good', MEDV.true), BTN('borderline', 'b', 'mid', MEDV.border)]];
  if (c.kind === 'junk') return [
    [BTN('KEEP', 'y', 'good', null, 'yes'), BTN('REJECT', 'n', 'bad', null, 'no')],
    [BTN('not pixel art, keep it', 'p', 'mid', null, 'notpix')]];
  // `canvas` is not an answer: it turns the card over to the strike
  if (c.kind === 'bg' && !c.it.canvas) return [
    [BTN('CANVAS', 'y', 'good', CANVAS), BTN('SCENE', 'n', 'mid', 'scene')]];
  if (c.kind === 'bg' || c.kind === 'fg') return [
    [BTN('RIGHT', 'y', 'good', 'right'), BTN('WRONG', 'n', 'bad', 'wrong')],
    c.kind === 'fg' ? [BTN('no clear subject', 'b', 'mid', 'nosubject')] : []];
  // a piece is wrong one of three ways, and which way decides the fix: a
  // merge is the gap or touching objects, a split is the gap or the mask.
  // `missed` is the fourth: m2f has 100 queries, so a 230-sprite GIF montage
  // came back with 75 coloured and the rest dark (589577, 2026-10-05) - not
  // a backdrop error, and not fixed by what fixes one
  if (c.kind === 'obj') return [
    [BTN('RIGHT', 'y', 'good', 'right'), BTN('MERGED', 'n', 'bad', 'merged')],
    [BTN('split', 's', 'mid', 'split'), BTN('mask wrong', 'b', 'mid', 'mask'),
     BTN('missed', 'm', 'mid', 'missed')]];
  // six relations, because "one object" hides three: an arbitrary cut has
  // no parts, a hat is a part of its wearer, and a head and a torso are both
  // parts of a third thing neither of them is
  // the second row is the gesture a tap makes, not an answer: the lit one
  // is the mode. DONE grades the card as it now stands; the other three say
  // why no tap could finish it
  if (c.kind === 'objj') return [
    [BTN('DONE', 'y', 'good', 'right'), BTN("CAN'T SPLIT", 'n', 'bad', 'merged')],
    // group and open are the dropped join deck's: a tap card is one object, and nothing is dealt under it
    [...['tap', 'join', 'cut', 'line', 'bad'].map(o => BTN(o, o === 'bad' ? 'd' : o[0], o === jop ? 'good' : 'mid', null, 'j' + o)),
     BTN('other cut', 'a', 'mid', null, 'jalt')],
    [BTN(zoom ? 'zoom out' : 'zoom', 'z', zoom || zarm ? 'good' : 'mid', null, 'zoom'),
     BTN('missed', 'm', 'mid', 'missed'), BTN('mask wrong', 'b', 'mid', 'mask')]];
  if (c.kind === 'objp') return [
    [BTN('SAME THING', 'y', 'good', 'same'), BTN('SEPARATE', 'n', 'bad', 'separate')],
    [BTN('orange part of blue', 'o', 'mid', 'a_of_b'), BTN('blue part of orange', 'b', 'mid', 'b_of_a'),
     BTN('both parts', 'p', 'mid', 'parts'), BTN('mask wrong', 'm', 'mid', 'mask')]];
  if (c.kind === 'pref') return [
    PREF.map((v, i) => BTN(String(i + 1) + '<span class="w">'
                           + esc((PREFM[v] || v).split(' ')[0]) + '</span>',
                           String(i + 1), '', v)),
    [BTN('not pixel art', 'p', 'mid', null, 'notpix')]];
  if (c.kind === 'attr')
    return [ASKED[c.attr][1].map((v, i) => BTN(esc(v), String(i + 1), 'opt', v))];
  // left and right are the swipe's (SWIPE): different left, same right
  if (c.kind === 'hand') return [
    [BTN('DIFFERENT', 'n', 'bad', 'different'), BTN('SAME ARTIST', 'y', 'good', 'same')],
    [BTN("can't tell", 'c', 'mid', 'unsure')]];
  if (c.kind === 'pair') return [
    [BTN('DIFFERENT', 'n', 'bad', 'different'), BTN('SAME', 'y', 'good', 'same')]];
  if (c.kind === 'ab') return [
    [BTN('A', 'a', 'opt', 'a'), BTN('TIE', 't', 'opt mid', 'tie'), BTN('B', 'b', 'opt', 'b')]];
  if (c.kind === 'style') return [
    [BTN('B', 'b', 'opt', 'b'), BTN('NEITHER', 'n', 'opt mid', 'none'), BTN('C', 'c', 'opt', 'c')]];
  if (c.kind === 'subject' || c.kind === 'name') return null;   // the typed answers
  return [[BTN('&#10005; NO', 'n', 'bad', null, 'no'), BTN('&#10003; YES', 'y', 'good', null, 'yes')]];
}

// the answers' letters, rebuilt per card; read before KEYS, because `y` on a
// medium card is an answer and not a yes
let CKEY = {};

function answers(c) {
  const L = c ? layout(c) : [];
  CKEY = {};
  $('#answers').innerHTML = L === null
    ? '<div class="write"><input id="subj" placeholder="' + (c.kind === 'name' ? 'e.g. knight, shield'
                                                           : 'what is it? e.g. a knight with a red shield') + '"'
      + ' autocomplete="off" autocapitalize="off" spellcheck="false" enterkeyhint="done">'
      + '<button class="bb ans good" data-act="write">save<small>enter</small></button></div>'
    : L.filter(r => r.length).map((r, i) => '<div class="row">' + r.map(b => {
        if (!b.act) CKEY[b.key] = b.val;
        return '<button class="bb ans ' + b.cls + (i ? ' sm' : '') + '" '
          + (b.act ? 'data-act="' + b.act + '"'
                   : 'data-class="' + esc(b.val) + '" title="' + esc(MEANS[b.val] || '') + '"')
          + '>' + b.face + '<small>' + esc(b.key) + '</small></button>';
      }).join('') + '</div>').join('');
}

// The run announcement. A switch of question mid-session is the one thing that
// costs a person their rhythm - they answer the previous question on the new
// card - so it is not a line of text that changes quietly: the deck stops and
// says so, once per run, and any key starts it.
let runDeck = null;
const ANN = {
  junk: ['Would you reject this image?', 'KEEP on the left, REJECT on the right. '
         + 'Reject moves it out of the corpus - u puts it back.'],
  medium: ['Is this pixel art?', 'Left is pixel art, right is not - and NOT PIXEL ART '
           + 'rejects it as it labels. borderline is for the band between the two, '
           + 'and it keeps the image.'],
  pref: ['How much do you want more like this?', '1 rejects it, 5 is a favourite.'],
  // scene is asked first, on the image alone, so the head (entry 106) gets it
  // as a property of the image: 16 of the first 40 wrongs were skies, and a
  // figure on a cloudy sky had been called right three times and wrong once
  // (§ 14fg)
  bg: ['Scene or canvas, then did the detector find the canvas?', 'First the image '
       + 'alone: SCENE if a sky, ground, sea or room would be lost if it turned '
       + 'transparent; CANVAS if the drawing sits on a fill. On CANVAS the strike '
       + 'appears: RIGHT if exactly the fill is struck (or nothing, when there is '
       + 'none), WRONG for any other strike: into the figure, too little, only a '
       + 'frame. One flat colour behind a lone sprite is canvas.'],
  // the rules are the owner's and the second labeller's, written down after
  // the first 84 cards split 18 ways mostly on convention - scenes answered
  // nosubject by one and graded by the other, kept ground, patterns (§ 14fg);
  // the drawn-object clause after the next 206 still split 18 right/wrong on
  // a kept moon, window or halo
  fg: ['Is the struck part behind the main subject?', 'Left is the image, right '
       + 'strikes through what the model calls backdrop. RIGHT when everything kept '
       + 'is what the image is about and everything struck is backdrop. Ground, a '
       + 'floor, a shadow or a burrow attached to the subject may stay, and so may '
       + 'a backdrop object drawn as part of the picture - a moon, a window, a halo '
       + 'behind a head; a stray bit '
       + 'of backdrop that clearly stands apart does not make it wrong. Several '
       + 'subjects, or a pattern of objects on a plain fill: RIGHT if every clear '
       + 'subject is kept, WRONG if one is struck or clear backdrop is kept. A scene '
       + 'is graded too - sky struck and ground kept can be right. NO CLEAR SUBJECT '
       + 'only when no mask could be right: a full-bleed texture, a scene with '
       + 'nothing separable.'],
  hand: ['Did one artist draw both?', 'Two images, maybe by one person. Judge how '
         + 'they are drawn - line, shading, how colours are picked, proportions - not '
         + 'what they show: one character drawn by two people is DIFFERENT. Swipe right '
         + "for same, left for different; can't tell when the two give nothing to go on."],
  style: ['Which is closer in style to A?', 'A is on top; pick whichever of B and C '
          + 'looks more like it was drawn the same way - palette, outline, shading, '
          + 'proportions - not the one showing the same thing. NEITHER when both are '
          + 'far from A; that is an answer, not a skip. Swipe left for B, right for C.'],
  ab: ['Which text describes the image better?', 'Two texts for one image, A and B, '
       + 'dealt blind. Pick the one that says what is drawn more truly and more usefully; '
       + 'TIE when neither is better. A made-up subject counts against a text. '
       + 'Swipe left for A, right for B.'],
  pair: ['Are these the same drawing?', 'A detector thinks these two are copies. SAME '
         + 'when it is one drawing: an exact copy, a recolour, another animation frame '
         + 'or pose of the same thing. DIFFERENT when it is another character or object, '
         + 'even drawn alike. SAME releases it to get its own caption; DIFFERENT clears '
         + 'the suspicion. Swipe right for same, left for different.'],
  // the owner's definition (2026-10-04): islands cannot make a part, so the
  // card grades the top level only, and a head or a shoe is never a piece here
  obj: ['Is each coloured piece one top-level object?', 'Left is the image, right colours '
        + 'each connected piece of the subject. A top-level object is a thing that would '
        + 'still make sense cut out on its own: whatever is worn, held, ridden or growing '
        + 'from it belongs to it (shoes, a sword in hand, a rider on a horse). Parts are '
        + 'never graded here. RIGHT when every piece is one such thing and nothing is '
        + 'missing. MERGED when one piece holds two things that only touch by layout - '
        + 'sheet frames, two figures side by side, an inventory grid. SPLIT when something '
        + 'attached was broken off its bearer (a loose bit of hair, a sword a pixel off '
        + 'the hand). Something drawn truly apart - a projectile in flight, a spell beside '
        + 'its caster - is its own object. MASK WRONG when backdrop is coloured. MISSED '
        + 'when clear objects are left dark, uncoloured. Text or a watermark as its own piece is fine. '
        + 'Tap two pieces to join them into one object (x undoes the fix): the next training run learns the fixed card.'],
  objj: ['Tap three times inside each part', 'The card is one object. Tap three times inside a part of it - a head, '
         + 'an arm, a held sword - spread over the part and away from its edge: it gets its own colour on the right. '
         + 'OTHER CUT (a) when the colour took too much or too little: the same taps, the model\'s next guess (it has up to three). '
         + 'A part never leaves its object. Whatever you leave in the object\'s first colour is just the rest of it. '
         + 'JOIN (j), then tap two parts: they are one. CUT (c), then tap: the patch of one colour under the tap becomes a part. '
         + 'LINE (l), then tap twice, either side of a part: it is cut along the line between the taps. ZOOM (z), then tap: the card is '
         + 'three times as large around that spot and taps still work; zoom again to go back. BAD (d), then tap a piece whose outline is wrong: it turns grey and is left out of training. '
         + 'x starts the card over. The dimmed pieces at the edge are other objects, each with a card of its own. '
         + 'DONE when every part you can name has a colour - also when the object has none. '
         + 'CAN\'T SPLIT when the object is really two things. MISSED when clear objects '
         + 'are dark. MASK WRONG when backdrop is coloured.'],
  objp: ['How do the orange and the blue piece relate?', 'The card is zoomed to two pieces of one cut; '
         + 'everything else is dimmed. SAME THING when the cut between them is arbitrary and neither half '
         + 'means anything alone (a figure cut at the waist by a seam). ORANGE PART OF BLUE / BLUE PART OF '
         + 'ORANGE when one is a real thing that belongs to the other: a hat, a held sword, a shield on its '
         + 'bearer. BOTH PARTS when each is a real part of one thing that is neither of them (a head and a '
         + 'torso, two wheels). SEPARATE when they are two objects that only touch or sit near by layout. '
         + 'MASK WRONG when either piece is not a thing at all - backdrop, a shadow, half of two objects.'],
};

function announce(c) {
  const key = M(c) + ':' + c.kind;
  if (key === runDeck) return false;
  const first = runDeck !== null;
  runDeck = key;
  if (!first) return false;         // the first card of a session explains itself
  const a = ANN[c.kind];
  if (!a) return false;
  $('#annq').textContent = a[0];
  $('#annh').textContent = a[1];
  $('#announce').hidden = false;
  return true;
}
const dismiss = () => { $('#announce').hidden = true; };

function render() {
  cur = Q[0];
  setZoom(null);
  answers(cur);
  // the housekeeping reject is not offered where the answer itself rejects, or
  // where the card is grading a detector rather than the image. An object card
  // is a training label, so a bad image there is one to retire (owner, 2026-10-07)
  $('#retire').hidden = !cur || ['junk', 'pref', 'bg', 'fg'].concat(MULTI).includes(cur.kind);
  $('#ask').className = '';
  cells(null);
  if (!cur) {
    setShot(null);
    $('#meta').textContent = '';
    $('#ask').innerHTML = '<div class="q">queue empty</div><div class="why open">' + (QMODE === 'rejectlike'
      ? 'Every candidate has an answer. <code>pad reject-like</code> ranks a fresh set.'
      : QMODE === 'suspects'
      ? (PENDING > 0
         ? PENDING + ' card' + (PENDING > 1 ? 's' : '') + ' still unanswered that this '
           + 'deck cannot see, so the next round will not deal. Reload once; if it '
           + 'persists, <code>./restart-browse.sh</code>.'
         : 'Every card has an answer, so the next round is being fitted on them and '
           + 'dealt - a few minutes. Reload then; <code>logs/pad-job-suspects-round.log</code> '
           + 'says where it is.')
      : QMODE === 'again'
      ? 'Every re-dealt card has its answer. <code>pad reask --deal medium --uniform 200</code> '
        + 'or <code>--ranked 200</code> deals more.'
      : QMODE === 'readgate'
      ? 'Every card of what the v4 gate retired is scored. '
        + '<code>.venv/bin/python probes/gate_read.py</code> reads them.'
      : QMODE === 'bg'
      ? 'Every background card has an answer. <code>pad bg --deal 20</code> deals more.'
      : QMODE === 'fg'
      ? 'Every subject card has an answer. <code>pad bg --deal-fg 75</code> deals more (GPU).'
      : QMODE === 'objj'
      ? 'Every tap card has an answer. <code>pad objects --taps</code> deals the stored proposals (GPU).'
      : QMODE === 'objp'
      ? 'Every pair card has an answer. <code>pad objects --pairs</code> deals the joins made since.'
      : QMODE === 'obj'
      ? 'Every object card has an answer. <code>pad objects --deal 100</code> deals more.'
      : QMODE === 'hand'
      ? 'Every same-artist card has an answer. <code>probes/author_hand.py</code> scores them.'
      : QMODE === 'style'
      ? 'Every style card has an answer. <code>probes/style_triplets.py</code> scores them.'
      : QMODE === 'pair'
      ? 'No suspected duplicate is left to ask about.'
      : QMODE === 'holdout'
      ? 'Every test card has an answer. The frozen model is scored on them once.'
      : QMODE === 'pref' || QMODE === 'prefhi'
      ? 'The draw came back empty, which means every random id it tried is already '
        + 'scored. Reload.'
      : QMODE === 'notpix'
      ? 'Nothing left scoring above the notpix review band.'
      : QMODE === 'medium'
      ? (PENDING > 0
         ? PENDING + ' card' + (PENDING > 1 ? 's' : '') + ' still unanswered that this '
           + 'deck cannot see. Reload once; if it persists, <code>./restart-browse.sh</code>.'
         : 'Every card has its medium, so the next round is being fitted, scored and '
           + 'dealt - a few minutes. Reload then; <code>logs/pad-job-medium-round.log</code> '
           + 'says where it is.')
      : QMODE === 'deck'
      ? 'Every sub-deck is answered out and the random draw came back empty, '
        + 'which should not happen. Reload.'
      : QMODE === 'attrs'
      ? (FOCUS ? 'Every family representative in the draw has been asked about '
                 + FOCUS + '. Clear the focus for the other three.'
               : 'Every family representative in the draw has all four answers.')
      : 'Nothing left that has a third caption to judge. Let the captioner '
        + 'pass run, then reload.') + '</div>';
    return;
  }
  const a = ASK[cur.kind](cur);
  if (cur.it.imgs) {
    setShot(null); cells(cur.it.imgs, cur.kind);
    $('#meta').innerHTML = cur.it.imgs.filter(m => m.id).map(m => '<a href="/i/' + m.id
      + '" target="_blank">#' + m.id + '</a>').join(' &middot; ');
  } else {
    setShot(shotSrc(cur.it));
    $('#meta').innerHTML = '<a href="/i/' + cur.it.id + '" target="_blank">#' + cur.it.id
      + '</a> &middot; ' + cur.it.source + ' &middot; ' + cur.it.size;
  }
  // with a subject (a caption, a tag) the question is its label and the subject
  // is the big line; without one the question is
  $('#ask').innerHTML = (a[1] ? '<div class="chiplab">' + a[0] + '</div><div class="q">'
                                + a[1] + '</div>' : '<div class="q">' + a[0] + '</div>')
    + (a[2] ? '<div class="why">' + a[2] + '</div>' : '');
  // the two texts are the card: shown whole, not as the one-line note
  if (cur.kind === 'ab') $('#ask').className = 'open ab';
  if (cur.kind === 'subject' || cur.kind === 'name') $('#subj').focus();
  // three ahead, decoded already: a sheet's object card is megabytes, and one
  // ahead left a big card still loading when a quick grade reached it
  // Keyed by url and kept while the card is in view, so a load in flight is
  // never retargeted or dropped before it lands.
  const want = Q.slice(0, 4).map(c => c.it.imgs ? c.it.imgs[0].src : shotSrc(c.it));
  for (const u of Object.keys(pre)) if (!want.includes(u)) delete pre[u];
  for (const u of want) if (!pre[u]) { pre[u] = new Image(); pre[u].src = u; }
  announce(cur);
}

// One answer, in the shape label_save already takes: a caption question is a
// verdict on the models behind that one line, a tag question is one tag chip,
// a class question is the single value `human_medium` holds.
function payload(c, ans, notpix) {
  // a re-ask saves as a fresh card of its deck, flagged for the answer log
  // a one-attribute card of the one deck saves as a focused one: the save
  // counts the card done off `focus`, or the cached draw hands it back
  const b = { id: c.it.id, mode: M(c), reask: c.it.reask || null,
              focus: FOCUS || (c.kind === 'attr' && c.it.deck ? c.attr : null), shown: [], wrong: [],
              tags: [], badtags: [], text: '' };
  if (c.kind === 'caption') { b.shown = c.p.models; if (!ans) b.wrong = c.p.models; }
  else if (c.kind === 'tag') { b.tags = [c.t]; if (!ans) b.badtags = [c.t]; }
  else if (c.kind === 'subject') b.text = ans;   // written as gt-human
  else if (c.kind === 'name') b.tags = NOUNS(ans);   // noun:<t>, ok
  else if (c.kind === 'attr') { b.attr = c.attr; b.value = ans; }
  // the score is `value`; `p` sends value='notpix' and the kind chip as medium
  else if (c.kind === 'pref') {
    b.value = notpix ? 'notpix' : ans;
    if (typeof notpix === 'string') b.medium = notpix;
  }
  else if (c.kind === 'bg' || c.kind === 'fg' || c.kind === 'obj') b.value = ans;
  else if (c.kind === 'objp' || c.kind === 'objj') { b.value = ans; b.pair = c.it.bg.key; }
  // what the card's own save needs to find its row again (multi_save/_undo)
  else if (MULTI.includes(c.kind)) {
    ['a', 'b', 'seed', 'm', 'auto', 'key'].forEach(k => { if (k in c.it) b[k] = c.it[k]; });
    b.value = ans;
  }
  else if (c.kind === 'junk') {
    b.keep = ans;
    if (notpix) b.notpix = true;
    if (typeof notpix === 'string') b.medium = notpix;    // the kind chip
  }
  else b.medium = ans;      // label_save settles is_pixel_art from it
  return b;
}
// what undo has to take back. 'gt-human' is not a verdict row at all - it is
// the caption the subject card wrote - and label_undo knows that.
const JUNKM = c => (m => m === 'suspects' ? 'reject_suspect'
            : m === 'holdout' ? 'reject_suspect:holdout' : 'reject_like')(M(c));
// ...and the extra row belongs to the *answer*, not the card: only the notpix
// press writes it, so undo has to be told which press it is taking back.
const NOUNS = s => s.split(',').map(t => t.trim().toLowerCase()).filter(Boolean);
const written = (c, notpix, ans) => c.kind === 'caption' ? c.p.models
                   : c.kind === 'name' ? NOUNS(ans).map(t => 'noun:' + t)
                   : c.kind === 'tag' ? [TAGP(c) + c.t]
                   : c.kind === 'subject' ? ['gt-human']
                   : c.kind === 'junk' ? (m => notpix ? [m, m + ':notpix'] : [m])(JUNKM(c))
                   : c.kind === 'pref' ? ['attr:pref']
                   : c.kind === 'bg' || c.kind === 'fg' ? ['attr:' + c.kind]
                   : c.kind === 'obj' ? ['attr:' + M(c)]
                   : c.kind === 'objp' || c.kind === 'objj' ? ['attr:' + c.kind + ':' + c.it.bg.key]
                   : c.kind === 'attr' ? ['attr:' + c.attr]
                   : MULTI.includes(c.kind) ? [] : ['is_pixel_art'];

function bar() {
  const rate = t0 ? (sess / ((Date.now() - t0) / 60000)).toFixed(1) : '–';
  $('#bar').innerHTML = '<b>' + sess + '</b> &middot; ' + rate + '/min'
    + (streak >= 10 ? ' &middot; streak ' + streak : '');
}

async function commit(ans, notpix) {
  // a class or subject question carries its own answer; yes/no is not one, and
  // `enter` reaches here from the keyboard whatever card is up.
  if (!cur || isYesNo(cur) === (typeof ans === 'string')) return;
  if ((cur.kind === 'subject' || cur.kind === 'name') && !(ans = ans.trim()))
    return toast(cur.kind === 'name' ? 'type a noun, or s to skip'
                                     : 'type what it is — that is the whole card');
  if (ans === CANVAS) { cur.it.canvas = true; return render(); }
  const c = cur, was = { medium: c.it.medium, gt: c.it.gt };
  // the card itself, not just its id: undo used to re-ask `questions()`, which
  // shuffles, so correcting an attribute handed back a *different* attribute of
  // the same image and the wrong answer stayed written.
  last = { id: c.it.id, models: written(c, notpix, ans), card: c, was: was,
           multi: MULTI.includes(c.kind) ? payload(c, ans) : null };
  last.models.forEach(m => { c.it.answered[m] = 1; });
  if (c.kind === 'medium') c.it.medium = ans;
  if (c.kind === 'attr') c.it.attrs[c.attr] = ans;
  if (c.kind === 'pref') c.it.attrs.pref = ans;
  if (c.kind === 'subject') c.it.gt = true;
  if (c.kind === 'subject' || c.kind === 'name') $('#subj').blur();
  Q.shift(); sess++; streak++;
  t0 = t0 || Date.now();
  render(); bar();
  // fill() only *after* the verdict is written: the queue is "images with a
  // question left", so topping up first hands back the image just judged.
  // The response is checked, because the card is already gone: a 500 or a
  // dropped LAN used to lose the verdict silently and the image came back a
  // session later looking like a queue that repeats itself.
  gone.add(K(c.it));
  const r = await fetch('/label/save',
                        { method: 'POST', body: JSON.stringify(payload(c, ans, notpix)) })
                  .catch(() => null);
  if (!r || !r.ok) {
    Q.push(c); last = null; sess--; streak = 0; bar();   // the back: cur is Q[0]
    toast('save failed — put back in the queue');
    if (!cur) render();
    return;
  }
  fill();
  if (c.kind === 'pref' && ans === '1')
    toast('#' + c.it.id + ' scored 1 and rejected · u puts it back');
  else if (c.kind === 'junk' && !ans)
    toast('#' + c.it.id + ' rejected · u puts it back');
  else if (notpix) toast('#' + c.it.id + ' kept, marked not pixel art');
  // the tally is a bench pass plus the notpix precision table, so it is not
  // worth a round trip per keystroke at 30+ answers a minute
  if (sess % 5 === 0) tally();
}

// How the override is doing, on the same five-answer beat as the rest of the
// tally: a target nobody can see is a session that runs past it. This is also
// where a met target arrives - the server has already stopped honouring the
// focus by then, so the page drops it too and the joint draw is back without a
// reload. With no focus the same strip says which attribute is thinnest, which
// is the one thing the deck's own stratification will not tell you.
let lapsed = false;
// the override ahead of the draw, when there is one: a list that is silently
// empty and a list that is silently ignored look identical from a card.
const wl = s => s.worklist
  ? 'worklist <b>' + s.worklist + '</b> left &middot; ' : '';
function focusbar(s) {
  const el = $('#focusbar'), f = s.focus;
  if (!el) return;              // the strip is the attributes deck's, only
  if (!f) {
    const n = {};
    s.attrs.forEach(a => { if (a.attr in ASKED) n[a.attr] = (n[a.attr] || 0) + a.n; });
    el.innerHTML = wl(s) + Object.keys(ASKED)
                     .map(a => a + ' <b>' + (n[a] || 0) + '</b>')
                     .join(' &middot; ');
    return;
  }
  el.innerHTML = wl(s) + '<b>' + f.attr + '</b> only &middot; ' + (f.value
    ? f.value + ' <b>' + f.have + '</b> / ' + f.target
    : 'no target');
  if (f.met && !lapsed) {
    lapsed = true; FOCUS = null;
    toast(f.value + ': ' + f.have + '/' + f.target + ' — back to the joint draw');
  }
}

// the flip rate per task, its exact interval, and the commonest flips
const FLIPS = s => s.flips.map(p => (
  '<tr><td>' + esc(p.task) + '</td><td>' + (p.flip / p.n).toFixed(3)
  + ' flip <span class="sub">[' + p.lo.toFixed(3) + ', ' + p.hi.toFixed(3) + ']</span></td><td>'
  + p.n + ' re-asked <span class="sub">' + esc(Object.entries(p.dirs)
      .map(([k, n]) => k + ' ' + n).join(', ')) + '</span></td></tr>'));

async function tally() {
  const s = await (await fetch('/label/stats.json?q=' + QMODE + '&focus='
    + encodeURIComponent(FOCUS || '') + '&until=' + encodeURIComponent(UNTIL))).json();
  $('#judged').textContent = s.images.toLocaleString() + ' images judged';
  // an empty deck rendered before the first stats call says "every card has an
  // answer"; this is where that turns out to be false, so re-render it
  const was = PENDING;
  PENDING = s.pending || 0;
  if (!cur && PENDING !== was) render();
  focusbar(s);
  const row = (a, b, c) => '<tr><td>' + a + '</td><td>' + b + '</td><td>' + c
    + '</td></tr>';
  $('#tally').innerHTML = (QMODE === 'pref' || QMODE === 'prefhi'
    // the histogram is in s.attrs already (one GROUP BY the page always asks
    // for), so the score deck's table costs no extra query
    ? (h => PREF.concat('notpix').map(v => row(
        v === 'notpix' ? 'not pixel art' : v + ' ' + (PREFM[v] || '').split(' ')[0],
        (h[v] || 0) + ' scored',
        h.n ? ((h[v] || 0) / h.n * 100).toFixed(1) + '%' : '')))(
        s.attrs.filter(a => a.attr === 'pref')
         .reduce((o, a) => (o[a.value] = a.n, o.n = (o.n || 0) + a.n, o), {}))
    : QMODE === 'holdout'
    ? row('test deck', s.holdout[0] + ' of ' + s.holdout[1] + ' answered',
          'scored once, on the frozen model')
    : QMODE === 'readgate'
    // entry 96's read, per source and band: the stratum fails above 2% at 4-5
    ? s.readgate.map(p => row(esc(p.k), p.n + ' scored',
        '<b class="' + (p.good / p.n > 0.02 ? '' : 'okw') + '">'
        + (p.good / p.n * 100).toFixed(1) + '% 4-5</b> <span class="sub">'
        + (p.one / p.n * 100).toFixed(1) + '% 1</span>'))
    : QMODE === 'again'
    // entry 100: how often the newest answer disagrees with the one before it
    ? FLIPS(s)
    : QMODE === 'deck'
    // the one deck reads both tables it is serving cards out of
    ? s.queue.map(p => row((p.pri || 'off') + ' \u00b7 ' + esc(p.deck), p.target == null ? 'until dealt out'
        : p.have + ' / ' + p.target + (p.have >= p.target ? ' met' : ''),
        '<span class="sub">' + esc(p.why) + '</span>'))
       .concat(FLIPS(s))
       .concat(s.rejectlike.map(p => row(esc(p.k), p.n
        ? (p.neg / p.n).toFixed(3) + ' rejected' : 'nothing answered', p.n + ' answered')))
       .concat(s.medium.map(p => row(esc(p.k), p.n + ' answered',
         p.other + ' not pixel art')))
    : QMODE === 'rejectlike' || QMODE === 'suspects'
    // entry 35's yardstick: the fraction rejected inside the top k, its exact
    // interval, and how much of that k is answered - a partial read says so.
    // The suspects deck sends one row per axis:side in the same shape.
    ? s.rejectlike.map(p => row(esc(p.k), p.n
        ? (p.neg / p.n).toFixed(3) + ' rejected <span class="sub">['
          + p.lo.toFixed(2) + ', ' + p.hi.toFixed(2) + ']</span>'
        : 'nothing answered', p.n + ' answered'))
    : QMODE === 'medium'
    // per stratum over every round; only `random` is a corpus rate
    ? s.medium.map(p => row(esc(p.k), p.n + ' answered',
        p.other + ' not pixel art &middot; kind right ' + p.right))
    : QMODE === 'notpix'
    ? s.notpix.map(p => row('cutoff ' + p.at.toFixed(3),
        p.prec === null ? '–' : p.prec.toFixed(3) + ' precision', p.neg + '/' + p.n))
    // the CI, and what closing it to CI_TARGET costs in cards. A captioner's
    // accuracy at +/-0.035 cannot separate any two arms this backlog argues
    // about, so the width is the number to watch and the count is the plan.
    : s.models.map(m => row(m.model, m.acc.toFixed(3) + ' &plusmn; '
        + '<b class="' + (m.ci <= s.target ? 'okw' : '') + '">'
        + m.ci.toFixed(3) + '</b>',
        'n=' + m.n + (m.left ? ' <span class="sub">+' + m.left + '</span>' : '')))
      .concat(s.tags.filter(t => t.n).map(t =>
        row('<i>' + esc(t.tag) + '</i>', t.prec.toFixed(3) + ' precision',
            'n=' + t.n)))
  ).concat(['rejectlike', 'suspects', 'again', 'holdout', 'pref', 'prefhi', 'readgate'].includes(QMODE) ? []
           : s.media.map(m => row(esc(m.medium), '', 'n=' + m.n))).join('');
}

const drop = k => {                          // every card of one image, gone
  Q = Q.filter(c => K(c.it) !== k);
  later = later.filter(c => K(c.it) !== k);
};

// One table, two input methods: every key and every button names an action
// here, so the phone cannot drift from the keyboard.
const ACT = {
  // a join card's gesture: the next taps mean this, and the row relights
  ...Object.fromEntries(['tap', 'join', 'group', 'open', 'cut', 'line', 'bad'].map(o => ['j' + o, () => { jop = o; picks = []; answers(cur); }])),
  // the same three taps, SAM's next mask: it found 36 of 50 parts with its first and 43 with one of its three
  jalt: () => lastTap && lastTap.id === cur.it.id + '/' + cur.it.bg.key ? join(lastTap.pts, 'tap', ++lastTap.alt) : toast('tap a part first'),
  zoom: () => { if (zoom) setZoom(null); else { zarm = true; toast('tap where to zoom in'); } answers(cur); },
  yes: () => commit(true),
  no: () => commit(false),
  // a keep that says why: the image stays, and the round it was dealt in counts
  // it against the bin's precision exactly as any other keep.
  // The card check is not the button's - row 0 generates a *keystroke* too, and
  // `p` unguarded reached `commit(true, ...)` on a caption or tag card, where
  // the yes/no guard passes and the payload is a plain yes. Two keys from `u`,
  // and it would have written silent accepts into the subject ruler.
  // The first press asks which medium (medium.labels trains the kind head on
  // it); a second press is the old one-keystroke keep with no kind.
  // The preference card carries no yes/no, so its answer is the string
  // 'notpix' and `commit`'s guard reads it as a card that brings its own
  // answer; a suspects card answers keep, with the category beside it.
  notpix: () => {
    if (!cur || (cur.kind !== 'junk' && cur.kind !== 'pref')) return;
    return cur.kind === 'pref' ? commit('notpix', true) : commit(true, true);
  },
  write: () => commit($('#subj').value),
  skip: () => { if (cur) { skipped.push(K(cur.it)); drop(K(cur.it)); streak = 0;
                           bar(); render(); fill(); } },
  // the one action here that takes a row out of the corpus, and on a phone it
  // sits a thumb-width from `skip` - hence the confirm the keyboard also gets.
  retire: () => {
    if (!cur || !confirm('Reject #' + cur.it.id + ' as manual_review?')) return;
    const id = cur.it.id;
    fetch('/reject?id=' + id, { method: 'POST' })          // same ordering as commit()
      .then(() => { toast('rejected: manual_review — `pad restore` reverses it');
                    fill(); });
    drop(id); render();
  },
  // focus mode, and the browser's own fullscreen with it where there is one
  // (not on an iPhone: the card then fills the page under Safari's bars)
  full: () => {
    const on = full(!document.body.classList.contains('focus'));
    const d = document.documentElement;
    if (on && d.requestFullscreen) d.requestFullscreen().catch(() => {});
    else if (!on && document.fullscreenElement) document.exitFullscreen();
  },
  // the filter bar's one action: read the three controls, write the url.
  focus: () => {
    const a = $('#focusform [name=focus]').value, uv = $('#uv'), un = $('#un');
    const p = new URLSearchParams({ q: 'attrs' });
    if (a) p.set('focus', a);
    if (a && uv.value) p.set('until', uv.value + ':' + un.value);
    location.search = p.toString();
  },
  undo: () => {
    if (!last) return toast('nothing to undo');
    const u = last, c = last.card; last = null;
    // a rejected card comes back through `pad restore`, under a new id, and
    // the server answers with it: the card is re-drawn from that one
    fetch('/label/undo', { method: 'POST', body: JSON.stringify(
                             u.multi || { id: u.id, models: u.models, path: c.it.path }) })
      .then(r => r.text()).then(t => {
        if (/^\d+$/.test(t) && +t !== c.it.id) { c.it.id = +t; if (cur === c) render(); }
        toast('undone'); sess = Math.max(0, sess - 1); streak = 0; bar(); tally(); });
    u.models.forEach(m => { delete c.it.answered[m]; });
    if (c.kind === 'attr') delete c.it.attrs[c.attr];
    if (c.kind === 'pref') delete c.it.attrs.pref;
    c.it.medium = u.was.medium; c.it.gt = u.was.gt;
    delete c.it.canvas;
    Q.unshift(c); render();
  },
};

// A split object card is fixed where it is graded: tap two pieces and they
// become one object in the card's fixed label, which the next `--cards` run
// trains on (objects.join). The m2f deck's splits - hair, a held sword - were
// fixed by hand otherwise. `x` drops the fix.
// A join card (objj) is made of the same taps, and four things a tap can
// mean (objects.edit): `jop` is which, and stays across cards - a sheet of
// split sprites is thirty joins in a row.
let picks = [], pickId = null, magged = false, jop = 'tap', lastTap = null;
const JOP = { t: 'tap', j: 'join', c: 'cut', l: 'line', d: 'bad' };
// A join card is the image and its pieces side by side, so on a phone a piece
// is a quarter of the screen wide at best and a foot is under the finger
// ("i need more zoom", 2026-10-08). The loupe only looks; this is a view a
// tap still lands in: `zoom` is its centre in the card's pixels, and `drawn`
// is the one place both the taps and the loupe learn of it.
const ZIN = 3;
let zoom = null, zarm = false;
function setZoom(z) {
  zoom = z; zarm = false;
  const s = $('#shot').style;
  if (!z) { s.backgroundSize = s.backgroundPosition = ''; return; }
  const d = drawn(), b = $('#shot').getBoundingClientRect();
  s.backgroundSize = d.w + 'px ' + d.h + 'px, 24px 24px';
  s.backgroundPosition = (d.x - b.x) + 'px ' + (d.y - b.y) + 'px, 0 0';
}
const tappable = c => c && (c.kind === 'objj' || c.kind === 'obj' && M(c) === 'obj');
function pick(cx, cy) {
  const d = drawn();
  const x = (cx - d.x) / d.w * nat.w, y = (cy - d.y) / d.h * nat.h;
  if (x < 0 || y < 0 || x >= nat.w || y >= nat.h) return;
  if (zarm) { setZoom({ x: x, y: y }); return answers(cur); }
  if (pickId !== cur.it.id) { picks = []; pickId = cur.it.id; }
  picks.push([Math.floor(x), Math.floor(y)]);
  const op = cur.kind === 'objj' ? jop : null;
  if (op === 'tap') {
    if (picks.length < 3) return toast(3 - picks.length + ' more');
    lastTap = { id: cur.it.id + '/' + cur.it.bg.key, pts: picks, alt: 0 };
  }
  if (!['open', 'bad', 'cut'].includes(op) && picks.length < 2) return toast(op === 'line' ? 'now tap where the line ends' : 'now tap the piece to ' + (op || 'join') + ' it to');
  join(picks, op);
  picks = [];
}
function join(pts, op, alt) {
  const id = cur.it.id;
  fetch('/obj/join', { method: 'POST', body: JSON.stringify({ id: id, pts: pts, op: op || undefined, alt: alt, key: cur.it.bg && cur.it.bg.key }) })
    .then(r => r.text()).then(t => {
      toast(t !== 'ok' ? (op === 'open' ? 'the model has nothing finer under it' : op === 'bad' ? 'tap a coloured piece'
                          : op === 'cut' ? 'that colour is the whole piece'
                          : op === 'tap' ? 'no part there: tap inside the object, or try other cut'
                          : op === 'line' ? 'the line has to cross the piece from edge to edge'
                          : 'tap two different coloured pieces')
            : { tap: 'part made', join: 'joined', group: 'grouped', open: 'opened', cut: 'cut out', line: 'cut along the line', bad: 'marked', drop: 'started over' }[op]
              || (pts.length ? 'joined' : 'fix dropped'));
      // the server draws the fixed label; a fresh url, or the cached card stays
      if (cur && cur.it.id === id) setShot(shotSrc(cur.it) + '?v=' + Date.now());
    });
}

document.addEventListener('click', e => {
  // the announcement eats exactly one click, so the press that dismisses it
  // cannot also answer the card it is standing in front of
  if (!$('#announce').hidden) { dismiss(); return; }
  // a hold that opened the loupe ends in a click too, which is not a tap
  if (tappable(cur) && e.target.closest('#shot') && !magged) return pick(e.clientX, e.clientY);
  const w2 = e.target.closest('#which [data-src]');
  if (w2) {
    useClean = w2.dataset.src === 'clean';
    document.querySelectorAll('#which [data-src]').forEach(
      x => x.classList.toggle('on', x === w2));
    if (cur) render();
    return;
  }
  if (e.target.closest('#ask .why')) return $('#ask').classList.toggle('open');
  const b = e.target.closest('[data-act]');
  if (b) { e.preventDefault(); return ACT[b.dataset.act](); }
  const c = e.target.closest('[data-class]');
  if (c) return commit(c.dataset.class);   // an answer button *is* the answer
});

document.addEventListener('keydown', e => {
  if (e.metaKey || e.ctrlKey || e.altKey || !cur) return;
  if (!$('#announce').hidden) { e.preventDefault(); return dismiss(); }
  // the subject card is the only one with a text field, and while it has the
  // focus every letter belongs to it - `s` must not skip the card being typed
  if (document.activeElement === $('#subj')) {
    if (e.key === 'Enter') { e.preventDefault(); ACT.write(); }
    else if (e.key === 'Escape') $('#subj').blur();
    return;
  }
  // the arena's own letters first: on a medium card `y` is "pixel art", not
  // the yes/no `KEYS` still holds for the caption deck
  if (CKEY[e.key] !== undefined) { e.preventDefault(); return commit(CKEY[e.key]); }
  const keyed = cur.kind === 'pref' ? PREF
              : cur.kind === 'medium' ? MEDIA
              : cur.kind === 'attr' ? ASKED[cur.attr][1] : null;
  if (keyed && e.key >= '1' && e.key <= '9' && keyed[+e.key - 1])
    return commit(keyed[+e.key - 1]);
  if (e.key === 'x' && tappable(cur)) { e.preventDefault(); picks = []; return join([], cur.kind === 'objj' ? 'drop' : null); }
  if (cur.kind === 'objj' && JOP[e.key]) { e.preventDefault(); return ACT['j' + JOP[e.key]](); }
  if (cur.kind === 'objj' && e.key === 'z') { e.preventDefault(); return ACT.zoom(); }
  if (cur.kind === 'objj' && e.key === 'a') { e.preventDefault(); return ACT.jalt(); }
  if (KEYS[e.key]) { e.preventDefault(); return ACT[KEYS[e.key]](); }
});

// The deck: swipe the image right for yes, left for no. Only the image drags,
// so the page still scrolls - which is why the gesture is not on the document,
// and why a mostly-vertical move hands control straight back to the browser.
const pane = $('#pane'), ghost = $('#ghost');
let sx = 0, sy = 0, live = false;
const THROW = 65;
// what a throw answers on a card that is not yes/no: [left, right]
const SWIPE = { hand: ['different', 'same'], pair: ['different', 'same'], style: ['b', 'c'], ab: ['a', 'b'] };

function slide(dx) {
  pane.style.transition = dx ? 'none' : 'transform .18s';
  pane.style.transform = dx ? 'translateX(' + dx + 'px) rotate(' + dx / 45 + 'deg)' : '';
  const st = cur && cur.kind === 'style';
  ghost.textContent = st ? (dx > 0 ? 'C' : 'B') : dx > 0 ? '✓' : '✕';
  ghost.style.color = st ? 'var(--accent)' : dx > 0 ? 'var(--good)' : 'var(--bad)';
  ghost.style.opacity = Math.min(1, Math.abs(dx) / 90);
}

// A long press is the only gesture the deck had left: horizontal is yes/no,
// vertical is the page, and a tap is nothing. So it magnifies. The loupe rides
// above the finger, because the pixels being judged are the ones the finger is
// covering, and it tracks the finger until the touch ends - one gesture in and
// out, no zoom state to undo before the next card.
const loupe = $('#loupe'), ZOOM = 5, R = 84, LIFT = 76, HOLD = 280;
let hold = null, mag = false, magT = null;

// #shot's background is `contain`, so the element's box is not the image's
// box. Mapping through the natural size is what keeps the loupe on the pixel
// touched - the same arithmetic `contain` does, run backwards.
function drawn(t) {
  const b = (t ? t.el : $('#shot')).getBoundingClientRect();
  const n = t ? { w: t.img.naturalWidth, h: t.img.naturalHeight } : nat;
  const z = zoom && (!t || t.img === shotImg);
  const s = Math.min(b.width / n.w, b.height / n.h) * (z ? ZIN : 1);
  const w = n.w * s, h = n.h * s;
  return z ? { x: b.x + b.width / 2 - zoom.x * s, y: b.y + b.height / 2 - zoom.y * s, w: w, h: h }
           : { x: b.x + (b.width - w) / 2, y: b.y + (b.height - h) / 2, w: w, h: h };
}

// which image the hold is on, chosen when it starts: the loupe can sit over
// the finger once it flips under it, and would then be the element there
function under(cx, cy) {
  const el = document.elementFromPoint(cx, cy), c = el && el.closest('#shot .cell');
  return c ? { el: c, img: c._img } : { el: $('#shot'), img: shotImg };
}
function magnify(cx, cy) {
  const t = magT = magT || under(cx, cy);
  if (!t.img.complete || !t.img.naturalWidth) return;
  const d = drawn(t), p = pane.getBoundingClientRect();
  const px = R - (cx - d.x) * ZOOM, py = R - (cy - d.y) * ZOOM;
  loupe.style.backgroundImage = 'url("' + t.img.src + '"), ' + CHK;
  loupe.style.backgroundSize = (d.w * ZOOM) + 'px ' + (d.h * ZOOM) + 'px, 24px 24px';
  loupe.style.backgroundPosition = px + 'px ' + py + 'px, 0 0';
  const top = cy - p.y - R - LIFT;
  loupe.style.left = Math.max(0, Math.min(p.width - 2 * R, cx - p.x - R)) + 'px';
  // near the top of the pane there is no room above the finger, so it flips
  // under it rather than being clipped off the card.
  loupe.style.top = (top < 0 ? cy - p.y + LIFT - R : top) + 'px';
  loupe.classList.add('on');
  mag = magged = true;
}

const unmagnify = () => { clearTimeout(hold); loupe.classList.remove('on'); mag = false; magT = null; };

pane.addEventListener('touchstart', e => {
  if (e.touches.length > 1) { live = false; unmagnify(); return; }  // a pinch
  sx = e.touches[0].clientX; sy = e.touches[0].clientY;
  magged = false;
  const x = sx, y = sy;
  hold = setTimeout(() => { live = false; slide(0); magnify(x, y); }, HOLD);
  live = isYesNo(cur) || !!(cur && SWIPE[cur.kind]);   // the rest have no left or right
}, { passive: true });

pane.addEventListener('touchmove', e => {
  if (mag) { e.preventDefault(); magnify(e.touches[0].clientX, e.touches[0].clientY); return; }
  const dx = e.touches[0].clientX - sx, dy = e.touches[0].clientY - sy;
  if (Math.abs(dx) > 8 || Math.abs(dy) > 8) clearTimeout(hold);   // a drag, not a hold
  if (!live) return;
  if (Math.abs(dy) > Math.abs(dx)) { live = false; slide(0); return; }  // a scroll
  e.preventDefault();
  slide(dx);
}, { passive: false });

pane.addEventListener('touchend', e => {
  const was = mag;
  unmagnify();
  if (!live || was) { live = false; return; }
  live = false;
  const dx = e.changedTouches[0].clientX - sx;
  slide(0);
  const sw = SWIPE[cur.kind];
  if (Math.abs(dx) > THROW) sw ? commit(sw[dx > 0 ? 1 : 0]) : dx > 0 ? ACT.yes() : ACT.no();
}, { passive: true });
pane.addEventListener('touchcancel', unmagnify, { passive: true });
// the long press belongs to the loupe. Without this Android opens its image
// menu over the loupe the instant it appears, and iOS the callout sheet.
pane.addEventListener('contextmenu', e => e.preventDefault());

// Desktop keeps the same gesture rather than a second one: hold the mouse down.
pane.addEventListener('pointerdown', e => {
  if (e.pointerType === 'touch') return;
  magged = false;
  hold = setTimeout(() => magnify(e.clientX, e.clientY), HOLD);
});
pane.addEventListener('pointermove', e => {
  if (mag) magnify(e.clientX, e.clientY);
});
addEventListener('pointerup', unmagnify);

// discoverable once, then never again - the hint is only true on a phone.
if (matchMedia('(hover: none)').matches && !localStorage.loupeSeen) {
  setTimeout(() => toast('hold the image to magnify'), 900);
  localStorage.loupeSeen = 1;
}

// The value select's options belong to the attribute chosen beside it (four
// for `edges`, three for `dither`), so they are rebuilt here rather than
// rendered once. Applying is `ACT.focus` and the button is a plain button: a
// native form submit inside the filter bar did nothing on the machine this is
// used from, and every other control on this page already goes through the one
// delegated click listener.
const ff = $('#focusform');
if (ff) {
  const uv = $('#uv'), un = $('#un');
  const sync = () => {
    const keep = uv.value, a = $('#focusform [name=focus]').value;
    uv.innerHTML = '<option value="">no target</option>'
      + (a ? ASKED[a][1] : []).map(v =>
          '<option' + (v === keep ? ' selected' : '') + '>' + esc(v) + '</option>').join('');
    uv.disabled = un.disabled = !a;
  };
  $('#focusform [name=focus]').addEventListener('change', sync);
  sync();
}

// Focus mode is a class on the body; which way it starts is remembered per
// browser, and a browser that never chose starts in it when it has no hover -
// a phone, where every pixel the page spends on a nav bar comes out of the
// image.
function full(on) {
  document.body.classList.toggle('focus', on);
  try { localStorage.focusMode = on ? '1' : '0'; } catch (e) {}
  return on;
}
let fm = null;
try { fm = localStorage.focusMode; } catch (e) {}
full(fm ? fm === '1' : matchMedia('(hover: none)').matches);

fill().then(() => { render(); bar(); tally(); });
