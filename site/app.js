/* Deuce - static site.
 *
 * Everything here is a renderer. No model runs in the browser: the exporter
 * (src/serving/export_static.py) precomputes every probability, simulation and
 * explanation, and this file only fetches and draws the result.
 *
 * Routes (hash, so GitHub Pages needs no server config, and every view can be
 * linked to):
 *   #/                      home
 *   #/tournaments[/<year>]  tournament list
 *   #/t/<slug>[/odds]       one tournament; /m/<i> selects match i
 *   #/players, #/p/<slug>   ratings and one player
 *   #/h2h[/<a>/<b>]         head-to-head
 *   #/record[/<year>]       track record
 * Older links (#/t/<slug>/draw, #/matchup/<a>/<b>) still resolve.
 */
'use strict';

const GROUP_ROUND = 'group stage';
const ROUND_ORDER = [GROUP_ROUND, 'first round', 'second round', 'third round',
                     'quarter-finals', 'semi-finals', 'final'];
const ROUND_NAME = {
  [GROUP_ROUND]: 'Group stage', 'first round': 'First round', 'second round': 'Second round',
  'third round': 'Third round', 'quarter-finals': 'Quarter-finals', 'semi-finals': 'Semi-finals',
  'final': 'Final',
};
const ROUND_ONE = {
  [GROUP_ROUND]: 'Group match', 'first round': 'First round', 'second round': 'Second round',
  'third round': 'Third round', 'quarter-finals': 'Quarter-final', 'semi-finals': 'Semi-final',
  'final': 'Final',
};

const TIER_NAME = { 100: 'Super 100', 300: 'Super 300', 500: 'Super 500', 750: 'Super 750', 1000: 'Super 1000' };
// Tier 1500 holds two different events; the label has to separate them.
const KIND_NAME = { worlds: 'World Championships', finals: 'World Tour Finals', olympics: 'Olympics' };
const tierName = t => (t.tier === 1500 ? KIND_NAME[t.kind] || 'Major' : TIER_NAME[t.tier] || String(t.tier));

// ---------------------------------------------------------------- utilities

const $ = (sel, root = document) => root.querySelector(sel);

/** h('div.cls', {attrs}, ...children). Text is always set as text, never HTML. */
function h(tag, attrs, ...kids) {
  const [name, ...cls] = tag.split('.');
  const n = document.createElement(name || 'div');
  if (cls.length) n.className = cls.join(' ');
  if (attrs && (typeof attrs !== 'object' || attrs instanceof Node || Array.isArray(attrs))) {
    kids.unshift(attrs);
    attrs = null;
  }
  for (const [k, v] of Object.entries(attrs || {})) {
    if (v == null || v === false) continue;
    if (k.startsWith('on')) n.addEventListener(k.slice(2), v);
    else if (k === 'style' && typeof v === 'object') Object.assign(n.style, v);
    else n.setAttribute(k, v === true ? '' : v);
  }
  const add = k => {
    if (k == null || k === false) return;
    if (Array.isArray(k)) k.forEach(add);
    else n.append(k instanceof Node ? k : document.createTextNode(String(k)));
  };
  kids.forEach(add);
  return n;
}

const chip = (t, lg) => h(`span.tc.tier-${t.tier}${t.kind ? '.kind-' + t.kind : ''}${lg ? '.lg' : ''}`, tierName(t));

// Tier badge: a shuttlecock's feather skirt seen from above, in the tier's
// colour, with the tier number in the cork. Drawn here, so it carries no BWF
// or sponsor marks. Majors get a gold ring and a short name.
const SVG = 'http://www.w3.org/2000/svg';
function svg(tag, attrs, ...kids) {
  const n = document.createElementNS(SVG, tag);
  for (const [k, v] of Object.entries(attrs)) n.setAttribute(k, v);
  n.append(...kids);
  return n;
}
// 16 feathers around a circle of radius r: dash + gap = one sixteenth of it.
const feathers = r => { const c = 2 * Math.PI * r / 16; return `${(c * 0.7).toFixed(2)} ${(c * 0.3).toFixed(2)}`; };
const MAJOR_MARK = { worlds: 'WC', finals: 'WTF', olympics: 'OG' };
function tierBadge(t) {
  const label = t.tier === 1500 ? MAJOR_MARK[t.kind] || 'M' : String(t.tier);
  return svg('svg', { class: `badge tier-${t.tier}${t.kind ? ' kind-' + t.kind : ''}`, viewBox: '0 0 64 64', width: 64, height: 64,
    role: 'img', 'aria-label': tierName(t) },
    svg('circle', { cx: 32, cy: 32, r: 26, fill: 'none', class: 'skirt', 'stroke-width': 10,
      'stroke-dasharray': feathers(26), transform: 'rotate(-90 32 32)' }),
    svg('circle', { cx: 32, cy: 32, r: 19.5, class: 'cork' }),
    svg('text', { x: 32, y: 32, 'text-anchor': 'middle', 'dominant-baseline': 'central',
      'font-size': label.length > 3 ? 10.5 : label.length > 2 ? 12.5 : 14 }, label));
}

// Whole percent for a single match, where the decimal is noise. Title chances
// bunch under 10%, so a ranked list keeps one decimal through the tail.
const pct = (p, fine) => (p * 100).toFixed(p >= 0.995 || p < 0.005 || (fine && p < 0.095) ? 1 : 0) + '%';
const pct1 = p => (p * 100).toFixed(1) + '%';
const ord = n => n + (['th', 'st', 'nd', 'rd'][(n % 100 - 20) % 10] || ['th', 'st', 'nd', 'rd'][n % 100] || 'th');
const favWord = r => (r === 1 ? 'favourite' : `${ord(r)} favourite`);
const isPlaceholder = name => /\bTBD\b|qualifier/i.test(name || '');

function fmtDate(iso, withYear) {
  const [y, m, d] = iso.split('-').map(Number);
  return new Date(Date.UTC(y, m - 1, d)).toLocaleDateString('en-GB',
    { day: 'numeric', month: 'short', year: withYear ? 'numeric' : undefined, timeZone: 'UTC' });
}

const _cache = new Map();
function getJSON(path) {
  if (!_cache.has(path))
    _cache.set(path, fetch(path).then(r => (r.ok ? r.json() : null)).catch(() => null));
  return _cache.get(path);
}

function copyButton(cls, label, hash) {
  const b = h(`button.${cls}`, { type: 'button' }, label);
  b.onclick = async () => {
    const url = location.href.split('#')[0] + hash;
    try { await navigator.clipboard.writeText(url); b.textContent = 'Link copied'; }
    catch (e) { prompt('Copy this link', url); }  // clipboard blocked (http, old browser)
  };
  return b;
}

// ---------------------------------------------------------------- state

const state = {
  index: [], players: [], playerBySlug: new Map(), playerByName: new Map(),
  rank: new Map(),           // slug -> rating rank, 1-based
  slug: null, doc: null, tab: 'draw', selected: null, explicit: false, lbMode: 'live',
};

const playerHref = name => {
  const p = state.playerByName.get(name);
  return p ? `#/p/${p.slug}` : null;
};

// ---------------------------------------------------------------- draw helpers

function groupRounds(matches) {
  // Export order is bracket order within a round; keep it exactly.
  const by = new Map();
  matches.forEach((m, i) => {
    if (!by.has(m.round)) by.set(m.round, []);
    by.get(m.round).push({ ...m, i });
  });
  return ROUND_ORDER.filter(r => by.has(r)).map(r => [r, by.get(r)]);
}

// How many players enter each round, counted back from the last round: every
// knockout match removes one player. Reading it off 2 x matches breaks on the
// Super 100/300 draws, which open with a preliminary round only part of the
// field plays.
function fieldSizes(rounds) {
  let alive = rounds.length ? rounds[rounds.length - 1][1].length : 0;
  const sizes = [];
  for (let i = rounds.length - 1; i >= 0; i--) { alive += rounds[i][1].length; sizes[i] = alive; }
  return sizes;
}
const roundLabel = (round, n) =>
  (['final', 'semi-finals', 'quarter-finals', GROUP_ROUND].includes(round) ? ROUND_NAME[round] : `Last ${n}`);

const winnerOf = m => (m.pending ? null : m.a_won ? m.a : m.b);
const calledOf = m => (m.pending || m.wo ? null : (m.p > 0.5) === !!m.a_won);

function championOf(doc) {
  const fin = doc.matches.filter(m => m.round === 'final' && !m.pending).pop();
  return fin ? winnerOf(fin) : null;
}

// The earliest round with a match still to play.
function nextRound(doc) {
  const pend = doc.matches.filter(m => m.pending).map(m => m.round);
  return pend.sort((a, b) => ROUND_ORDER.indexOf(a) - ROUND_ORDER.indexOf(b))[0] || null;
}

const liveText = round => (round ? `${ROUND_NAME[round] || round} next` : 'In progress');

// ---------------------------------------------------------------- home

function tournamentRow(t) {
  const s = t.summary || {};
  let w, sub;
  if (t.status === 'live') {
    w = h('span.w.live', liveText(s.next));
    sub = s.fav ? `Pre-draw favourite: ${s.fav} (${pct1(s.fav_p)})` : '';
  } else if (t.status === 'upcoming') {
    w = h('span.w', 'Not started');
    sub = s.fav ? `Favourite: ${s.fav} (${pct1(s.fav_p)})` : '';
  } else {
    w = h('span.w', s.winner ? `Winner: ${s.winner}` : 'Result not available');
    sub = s.winner_p != null ? `${pct1(s.winner_p)} before the draw · ${favWord(s.winner_rank)}` : '';
  }
  return h('a.rw.trow', { href: `#/t/${t.slug}` },
    h('span', chip(t)),
    h('span', h('span.nm', t.name), h('span.dt.num', fmtDate(t.date))),
    w, h('span.sub', sub));
}

function seasonTotals(year) {
  let hit = 0, n = 0;
  for (const t of state.index)
    if (t.date.startsWith(year) && t.summary) { hit += t.summary.hit; n += t.summary.n; }
  return { hit, n };
}

function renderHome(main) {
  const idx = state.index;
  const live = idx.filter(t => t.status === 'live');
  const next = idx.filter(t => t.status === 'upcoming').sort((a, b) => a.date.localeCompare(b.date))[0];
  const year = (idx.find(t => t.status !== 'upcoming') || idx[0] || { date: '' }).date.slice(0, 4);
  const tot = seasonTotals(year);

  const side = h('div.hero-side');
  for (const t of live) {
    side.append(h('a.rw.hero-box.live', { href: `#/t/${t.slug}` },
      h('div.k', h('span.live-dot', 'Live now')),
      h('div.v', t.name, ' ', chip(t)),
      h('div.s', t.summary ? liveText(t.summary.next) : 'In progress')));
  }
  if (next) {
    side.append(h('a.rw.hero-box', { href: `#/t/${next.slug}` },
      h('div.k', 'Next'), h('div.v', next.name, ' ', chip(next)),
      h('div.s', `Starts ${fmtDate(next.date)}.`)));
  }
  if (tot.n) {
    side.append(h('div.hero-box',
      h('div.k', `${year} season`),
      h('div.v', `Favourite won ${tot.hit.toLocaleString('en')} of ${tot.n.toLocaleString('en')} matches (${Math.round(100 * tot.hit / tot.n)}%)`),
      h('a.link', { href: '#/record' }, 'Track record')));
  }

  main.append(
    h('section.hero',
      h('div.hero-main',
        h('h1', "Men's singles win chances for the BWF World Tour"),
        h('p', "Every match gets a win chance before it starts, based on each player's earlier results. Results are added once the match is played.")),
      side),
    h('section.latest',
      h('div.sec-head', h('h2', 'Latest tournaments'), h('a.link', { href: '#/tournaments' }, 'All tournaments')),
      idx.filter(t => t.status !== 'upcoming').slice(0, 8).map(tournamentRow),
      h('div.notes',
        h('div', h('b', 'Reading a chance'), h('span', '70% means the player is expected to win about 7 of 10 such matches.')),
        h('div', h('b', 'Data'), h('span', 'Results of World Tour events from Wikipedia. Chances for a tournament use only matches played before it.')))));
}

// ---------------------------------------------------------------- tournament list

function seasonsOf() { return [...new Set(state.index.map(t => t.date.slice(0, 4)))].sort().reverse(); }

function seasonButtons(cur, base) {
  return h('div.seasons', seasonsOf().map(y =>
    h('button', { type: 'button', 'aria-pressed': String(y === cur), onclick: () => { location.hash = `${base}/${y}`; } }, y)));
}

function renderList(main, year) {
  const years = seasonsOf();
  const current = (state.index.find(t => t.status !== 'upcoming') || state.index[0] || { date: '' }).date.slice(0, 4);
  year = years.includes(year) ? year : current;
  const rows = state.index.filter(t => t.date.startsWith(year));
  // Live and upcoming events are shown with the current season whatever year
  // they fall in: the Malaysia Open in January belongs to "what's next".
  const now = year === current ? state.index : rows;
  const groups = [
    ['Live now', now.filter(t => t.status === 'live')],
    ['Upcoming', now.filter(t => t.status === 'upcoming').reverse(), 'Chances appear once the draw is out.'],
    ['Finished', rows.filter(t => t.status === 'complete')],
  ];
  main.append(h('section.pagehead', h('h1', 'Tournaments'), seasonButtons(year, '#/tournaments')));
  for (const [name, list, note] of groups) {
    if (!list.length) continue;
    main.append(h('section.tgroup', h('h2', name, note ? h('small', note) : null), list.map(tournamentRow)));
  }
}

// ---------------------------------------------------------------- tournament

function matchCell(m, doc, live) {
  const unknown = isPlaceholder(m.a) || isPlaceholder(m.b);
  const called = calledOf(m);
  const cls = called == null ? '' : called ? '.called' : '.upset';
  const side = (name, seed, p, won) =>
    h(`div.side${won ? '.won' + cls : ''}`,
      h('span.seed.mono', seed ? String(seed) : ''),
      h('span.pn', name),
      h('span.pp.num', unknown ? '–' : pct(p)));
  let tag = null;
  if (m.pending) tag = live && !unknown ? h('span.tag.today', 'Not played') : null;
  else if (m.wo) tag = h('span.tag', m.score ? 'Retired' : 'Walkover');
  else if (!called) tag = h('span.tag.upset', 'Upset');
  const aWon = m.pending ? null : !!m.a_won;
  const label = `${m.a} ${unknown ? '' : pct(m.p)} vs ${m.b} ${unknown ? '' : pct(1 - m.p)}`
    + (m.pending ? ', not played yet' : `, ${winnerOf(m)} won` + (called === false ? ', upset' : ''));
  return h(`button.m${m.pending ? '.pending' : ''}`,
    { type: 'button', 'data-mi': m.i, 'aria-pressed': String(state.selected === m.i), 'aria-label': label,
      onclick: () => selectMatch(m.i) },
    side(m.a, m.a_seed, m.p, aWon === true),
    side(m.b, m.b_seed, 1 - m.p, aWon === false),
    h('div.mf', h('span.sc.num', m.pending ? '' : m.score || ''), tag));
}

function selectMatch(i) {
  location.hash = `#/t/${state.slug}/m/${i}`;
}

function groupsPanel(doc, groupMatches, live) {
  const ko = new Set(doc.matches.filter(m => m.round !== GROUP_ROUND).flatMap(m => [m.a, m.b]));
  return h('div.groups', doc.groups.map(g => {
    const names = new Set(g.players.map(p => p.name));
    const mine = groupMatches.filter(m => names.has(m.a) && names.has(m.b));
    const rec = new Map(g.players.map(p => [p.name, { name: p.name, w: 0, l: 0 }]));
    for (const m of mine) {
      if (m.pending || m.wo) continue;
      rec.get(winnerOf(m)) && rec.get(winnerOf(m)).w++;
      const los = m.a_won ? m.b : m.a;
      rec.get(los) && rec.get(los).l++;
    }
    // Who went through is read off the knockout draw, not re-derived from the
    // table: a tie or a voided match decides it in ways W-L cannot show.
    const rows = [...rec.values()].sort((x, y) => (ko.has(y.name) - ko.has(x.name)) || (y.w - x.w) || (x.l - y.l));
    return h('div',
      h('div.ghead', `${g.name} · top two go through`),
      rows.map(r => h(`div.grow${ko.has(r.name) ? '.adv' : ''}`,
        h('span', r.name + (ko.has(r.name) ? ' · through' : '')), h('span.num', `${r.w}–${r.l}`))),
      h('div.gmatches', mine.map(m => matchCell(m, doc, live))));
  }));
}

function renderRail(doc, m, live) {
  const rail = h(`aside.rail${state.explicit ? '.open' : ''}`, { 'aria-label': 'Match details' });
  rail.append(h('button.rail-close', { type: 'button', 'aria-label': 'Close', onclick: () => { location.hash = `#/t/${doc.slug}`; } }, '✕'));
  if (!m) return rail;
  const unknown = isPlaceholder(m.a) || isPlaceholder(m.b);
  const won = m.pending ? null : !!m.a_won;
  const who = (name, nat, on) => {
    const href = playerHref(name);
    return h(href ? 'a.who' : 'span.who', { href, class: on ? 'who on' : 'who' }, name, nat ? h('small', nat) : null);
  };
  const onA = won !== false, onB = won !== true;
  rail.append(
    h('div.rd', `${ROUND_ONE[m.round] || m.round} · ${doc.tournament}`),
    h('div.pair',
      who(m.a, m.a_nat, onA), h(`div.pct.num${onA ? '.on' : ''}`, unknown ? '–' : pct(m.p)),
      who(m.b, m.b_nat, onB), h(`div.pct.num${onB ? '.on' : ''}`, unknown ? '–' : pct(1 - m.p))));
  if (!unknown) rail.append(h('div.split', h('i', { style: { width: (m.p * 100).toFixed(1) + '%' } }), h('i')));

  const fav = m.p >= 0.5 ? m.a : m.b, favp = pct(Math.max(m.p, 1 - m.p));
  const called = calledOf(m);
  let verdict;
  if (unknown) verdict = h('p.verdict', 'One player is not known yet, so there is no chance to show.');
  else if (m.pending) verdict = h('p.verdict', h('b', 'Not played yet. '), `Favourite: ${fav} (${favp}).`);
  else if (m.wo) verdict = h('p.verdict', h('b', m.score ? 'Retired. ' : 'Walkover. '),
    `${winnerOf(m)} went through. Not counted in the track record.`, h('span.sc.num', m.score || ''));
  else verdict = h('p.verdict', h(`b.${called ? 'g' : 'o'}`, called ? 'Favourite won. ' : 'Upset. '),
    called ? `${fav} was favoured at ${favp}.` : `${fav} was favoured at ${favp}. ${winnerOf(m)} won.`,
    h('span.sc.num', m.score || ''));
  rail.append(verdict);

  if (!unknown && m.shap && m.shap.length) {
    const max = Math.max(...m.shap.map(d => Math.abs(d.s)), 1e-6);
    const w = v => (Math.abs(v) / max * 100).toFixed(0) + '%';
    rail.append(h('div.factors',
      h('h3', 'Main factors'),
      h('div.fhead', h('span'), h('div', h('span', `Favours ${m.a}`), h('span', `Favours ${m.b}`))),
      m.shap.slice(0, 6).map(d => h('div.frow', h('span', d.f),
        h('div.fbar',
          h('div', d.s > 0 ? h('i.a', { style: { width: w(d.s), height: '100%' } }) : null),
          h('div', d.s < 0 ? h('i.b', { style: { width: w(d.s), height: '100%' } }) : null))))));
  }
  const pa = state.playerByName.get(m.a), pb = state.playerByName.get(m.b);
  rail.append(h('div.rail-links',
    pa && pb ? h('a.link', { href: `#/h2h/${pa.slug}/${pb.slug}` }, 'Head-to-head') : null,
    copyButton('link', 'Copy link to this match', `#/t/${doc.slug}/m/${m.i}`)));
  return rail;
}

function renderDraw(doc, live) {
  const rounds = groupRounds(doc.matches);
  const sizes = fieldSizes(rounds);
  const groupRow = doc.format === 'groups' && doc.groups ? rounds.find(([r]) => r === GROUP_ROUND) : null;
  const ladder = rounds.map((r, i) => [...r, sizes[i]]).filter(([r]) => !(groupRow && r === GROUP_ROUND));

  const main = h('div.draw-main');
  if (groupRow) main.append(groupsPanel(doc, groupRow[1], live));
  if (ladder.length) {
    const scroller = h('div.bracket-scroll');
    // How each round feeds the next, which is what the connector lines draw.
    // A knockout halves: two matches join into the one their winners meet in.
    // A preliminary round feeds a round of the same size one-to-one. A draw
    // with missing matches cannot say which feeds which, so it gets no lines
    // rather than lines that claim a pairing.
    const wires = ladder.map(([, ms], k) => {
      const next = ladder[k + 1];
      return !next ? 'last' : next[1].length * 2 === ms.length ? 'halve'
        : next[1].length === ms.length ? 'straight' : 'none';
    });
    const cols = ladder.map(([round, ms, n], k) => {
      const wire = wires[k];
      const fed = k > 0 && wires[k - 1] !== 'none';
      const pairs = [];
      const step = wire === 'halve' ? 2 : 1;
      for (let j = 0; j < ms.length; j += step) pairs.push(ms.slice(j, j + step));
      return h(`div.round.w-${wire}${fed ? '.fed' : ''}`,
        h('div.round-name', roundLabel(round, n)),
        h('div.round-body', pairs.map(pr => h('div.pair', pr.map(m => h('div.slot', matchCell(m, doc, live)))))));
    });
    // On a phone only one or two rounds fit, so name them all and let a tap
    // scroll the draw to that round.
    if (ladder.length > 1) {
      main.append(h('nav.round-jump', { 'aria-label': 'Rounds' }, ladder.map(([round, , n], k) =>
        h('button', { type: 'button', onclick: () => {
          scroller.scrollTo({ left: cols[k].offsetLeft - scroller.firstChild.offsetLeft, behavior: 'smooth' });
        } }, roundLabel(round, n)))));
    }
    scroller.append(h('div.bracket', cols));
    main.append(scroller);
  }
  // Default to the latest match that has a result (or the next to be played),
  // so a wide screen always shows one explained match beside the draw.
  let sel = state.selected != null ? doc.matches[state.selected] : null;
  if (!sel) {
    const pend = doc.matches.map((m, i) => ({ ...m, i })).filter(m => m.pending && !isPlaceholder(m.a) && !isPlaceholder(m.b));
    const done = doc.matches.map((m, i) => ({ ...m, i })).filter(m => !m.pending);
    sel = live && pend.length ? pend[0] : done[done.length - 1] || null;
  } else sel = { ...sel, i: state.selected };
  return h('div.draw', main, renderRail(doc, sel, live));
}

function renderOdds(doc) {
  const wrap = h('div');
  const hasLive = Array.isArray(doc.leaderboard_live) && doc.leaderboard_live.length;
  const mode = hasLive ? state.lbMode : 'pre';
  const board = mode === 'live' ? doc.leaderboard_live : doc.leaderboard;
  if (hasLive) {
    wrap.append(h('div.toggle',
      [['live', 'Now'], ['pre', 'Before the draw']].map(([k, l]) =>
        h('button', { type: 'button', 'aria-pressed': String(mode === k), onclick: () => { state.lbMode = k; render(); } }, l))));
  }
  wrap.append(h('p.odds-note', mode === 'live'
    ? 'Chances of reaching each stage, given the results so far, from 10,000 simulations of the rest of the draw.'
    : 'Chances before the first match of reaching each stage, from 10,000 simulations of the draw.'));
  if (!board || !board.length) {
    wrap.append(h('p.empty', 'No simulation for this draw: the bracket on Wikipedia is incomplete.'));
    return wrap;
  }
  const rounds = groupRounds(doc.matches);
  const sizes = fieldSizes(rounds);
  const sizeOf = r => { const i = rounds.findIndex(x => x[0] === r); return i >= 0 ? sizes[i] : null; };
  const head = (doc.adv_rounds || []).map(r =>
    r === 'final' ? 'Reach final' : r === 'semi-finals' ? 'Reach semis' : r === 'quarter-finals' ? 'Reach quarters'
      : sizeOf(r) ? `Reach last ${sizeOf(r)}` : `Reach ${ROUND_NAME[r] || r}`);
  const champ = championOf(doc);
  const top = board[0].p || 1;
  wrap.append(h('div.odds-wrap', h('table.odds',
    h('thead', h('tr', h('th', 'Player'), head.map(x => h('th', x)), h('th.win', 'Win it'))),
    h('tbody', board.slice(0, 32).map(r => h('tr',
      h('td', h('b', r.name), h('span.nat', r.nat || ''), r.name === champ ? h('span.tag', 'Winner') : null),
      (r.adv || []).map(a => h('td', pct(a))),
      h('td', h('div.wbar', h('div', h('i', { style: { width: (r.p / top * 100).toFixed(1) + '%' } })), h('span', pct(r.p, true))))))))));
  return wrap;
}

function favouriteFate(doc, fav) {
  const champ = championOf(doc);
  if (champ === fav) return ['Won the title', 'good'];
  const mine = doc.matches.filter(m => !m.pending && (m.a === fav || m.b === fav));
  const lost = mine.filter(m => winnerOf(m) !== fav);
  const ko = lost.find(m => m.round !== GROUP_ROUND);
  if (ko) return [`Lost in the ${(ROUND_NAME[ko.round] || ko.round).toLowerCase()} to ${winnerOf(ko)}`, 'bad'];
  if (doc.format === 'groups' && doc.matches.some(m => m.round !== GROUP_ROUND && (m.a !== fav && m.b !== fav))
      && !doc.matches.some(m => m.round !== GROUP_ROUND && (m.a === fav || m.b === fav)))
    return ['Out in the group stage', 'bad'];
  return doc.status === 'complete' ? ['', ''] : ['Still in', ''];
}

function renderTournament(main) {
  const meta = state.index.find(t => t.slug === state.slug);
  const doc = state.doc;
  if (!doc) {
    main.append(h('section.pagehead', h('h1', meta ? meta.name : 'Tournament not found'),
      h('p.lede', meta ? 'No draw is available for this tournament yet.' : 'Check the link, or pick one from the list.'),
      h('p', h('a.link', { href: '#/tournaments' }, 'All tournaments'))));
    return;
  }
  const live = doc.status === 'live';
  const i = state.index.findIndex(t => t.slug === doc.slug);
  const newer = i > 0 ? state.index[i - 1] : null;      // index is newest first
  const older = i >= 0 && i < state.index.length - 1 ? state.index[i + 1] : null;

  const pre = doc.leaderboard || [];
  const champ = championOf(doc);
  const facts = h('dl.facts');
  if (pre.length) {
    const [fate, cls] = favouriteFate(doc, pre[0].name);
    facts.append(h('div', h('dt', 'Pre-draw favourite'), h('dd', pre[0].name),
      h('dd.s', `${pct1(pre[0].p)} before the draw`),
      fate ? h(`dd.s${cls ? '.' + cls : ''}`, fate) : null));
  }
  if (champ) {
    const k = pre.findIndex(r => r.name === champ);
    facts.append(h('div', h('dt', 'Winner'), h('dd', champ),
      h('dd.s', k >= 0 ? `${pct1(pre[k].p)} before the draw · ${favWord(k + 1)}` : '')));
  } else if (live && doc.leaderboard_live && doc.leaderboard_live.length) {
    const now = doc.leaderboard_live[0];
    facts.append(h('div', h('dt', 'Favourite now'), h('dd', now.name), h('dd.s', `${pct1(now.p)}, given the results so far`)));
  } else if (doc.status !== 'complete') {
    facts.append(h('div', h('dt', 'Winner'), h('dd', 'Not decided')));
  }
  if (doc.accuracy && doc.accuracy.n) {
    const a = doc.accuracy;
    facts.append(h('div', h('dt', 'Favourite won'), h('dd', `${a.hit} of ${a.n} matches`),
      h('dd.s', `${Math.round(100 * a.hit / a.n)}%${live ? ' so far' : ''} · walkovers not counted`)));
  }
  const status = live ? liveText(nextRound(doc)) : doc.status === 'upcoming' ? 'Not started' : 'Finished';

  main.append(h('section.thead',
    h('div.crumbs',
      older ? h('a', { href: `#/t/${older.slug}` }, `‹ ${older.name}`) : null,
      older ? h('span.sep', '|') : null,
      h('a.all', { href: `#/tournaments/${doc.date.slice(0, 4)}` }, 'All tournaments'),
      newer ? h('span.sep', '|') : null,
      newer ? h('a', { href: `#/t/${newer.slug}` }, `${newer.name} ›`) : null),
    h('div.thead-row',
      h('div.thead-title',
        live ? h('div.chips', h('span.live-dot', 'LIVE')) : null,
        h('div.title-badge', tierBadge(doc), h('h1', doc.tournament)),
        h('div.meta', h('span', `${doc.host} · from ${fmtDate(doc.date, true)} · ${status}`),
          copyButton('btn', 'Copy link', `#/t/${doc.slug}`))),
      facts)));

  const odds = state.tab === 'odds';
  main.append(h('div.tabbar',
    h('nav.tabs', { 'aria-label': 'Tournament views' },
      h('a', { href: `#/t/${doc.slug}`, 'aria-current': odds ? null : 'page' }, 'The draw'),
      h('a', { href: `#/t/${doc.slug}/odds`, 'aria-current': odds ? 'page' : null }, 'Title chances')),
    odds ? null : h('div.legend',
      h('span', "Numbers are each player's chance before the match."),
      h('span', h('i.g'), 'Favourite won'), h('span', h('i.o'), 'Upset'))));
  main.append(odds ? renderOdds(doc) : renderDraw(doc, live));
}

// ---------------------------------------------------------------- players

function renderPlayers(main) {
  const top = state.players[0] ? state.players[0].elo : 2000;
  const tbody = h('tbody');
  const fill = q => {
    tbody.textContent = '';
    const ql = q.trim().toLowerCase();
    state.players.forEach((p, i) => {
      if (ql && !p.name.toLowerCase().includes(ql) && !(p.nat || '').toLowerCase().includes(ql)) return;
      tbody.append(h('tr',
        h('td.r.num', String(i + 1)),
        h('td', h('a', { href: `#/p/${p.slug}` }, p.name), h('span.nat', p.nat || '')),
        h('td.e.num', String(Math.round(p.elo))),
        h('td.bar', h('div.rbar', h('i', { style: { width: Math.max(4, (p.elo - 1300) / (top - 1300) * 100).toFixed(0) + '%' } })))));
    });
    if (!tbody.children.length) tbody.append(h('tr', h('td', { colspan: '4', class: 'empty' }, 'No players match.')));
  };
  const input = h('input.filter', { type: 'search', placeholder: 'Filter by name or country', 'aria-label': 'Filter players' });
  input.oninput = () => fill(input.value);
  fill('');
  main.append(
    h('section.pagehead', h('h1', 'Player ratings'),
      h('p.lede', "Deuce's rating, from match results only. Not the official BWF ranking. Active players only."), input),
    h('table.ranks', h('thead', h('tr', h('th', '#'), h('th', 'Player'), h('th', { style: { textAlign: 'right', paddingRight: '16px' } }, 'Rating'), h('th.bar', ''))), tbody));
}

async function renderPlayer(main, slug) {
  const p = state.playerBySlug.get(slug);
  const card = p ? await getJSON(`data/player/${slug}.json`) : null;
  if (!p || !card) {
    main.append(h('section.pagehead', h('h1', 'Player not found'), h('p', h('a.link', { href: '#/players' }, 'All players'))));
    return;
  }
  const form = [...(card.form || [])].reverse();   // newest first
  const w = form.filter(f => f.won).length;
  main.append(
    h('section.phead',
      h('div', h('div', { style: { fontSize: '13px', color: 'var(--mut)' } }, card.nat || ''), h('h1', card.name)),
      h('dl.facts',
        h('div', h('dt', 'Deuce rating'), h('dd.num', String(Math.round(card.elo)))),
        h('div', h('dt', 'Rank among active players'), h('dd', `#${state.rank.get(slug)}`)),
        form.length ? h('div', h('dt', `Last ${form.length} matches`), h('dd', `${w} won`), h('dd.s', `${form.length - w} lost`)) : null)),
    h('section.form-list',
      h('h2', { style: { marginBottom: '10px' } }, 'Recent matches'),
      form.length ? form.map(f => h('div.form-row', h(`b.${f.won ? 'w' : 'l'}`, f.won ? 'Won' : 'Lost'),
        h('div',
          h('div', 'vs ', playerHref(f.opp) ? h('a', { href: playerHref(f.opp) }, f.opp) : f.opp),
          f.t ? h('div.s', f.slug ? h('a', { href: f.mi != null ? `#/t/${f.slug}/m/${f.mi}` : `#/t/${f.slug}` }, f.t) : f.t,
            f.round ? ` · ${ROUND_ONE[f.round] || f.round}` : '', f.score ? h('span.num', ` · ${f.score}`) : '') : null),
        h('span.fp.num', f.p != null ? pct(f.p) : '', f.p != null ? h('small', 'chance') : null)))
        : h('p.empty', 'No recent matches on record.'),
      h('p', { style: { marginTop: '18px' } },
        h('a.link', { href: `#/h2h/${slug}/${(state.players[0].slug === slug ? state.players[1] : state.players[0]).slug}` }, 'Compare with another player'))));
}

// ---------------------------------------------------------------- head-to-head

async function renderH2H(main, aSlug, bSlug) {
  const P = state.players;
  const A = state.playerBySlug.get(aSlug) || P[0];
  const B = state.playerBySlug.get(bSlug) || (P[1] === A ? P[0] : P[1]);
  const byName = [...P].sort((x, y) => x.name.localeCompare(y.name));
  const select = (label, cur, other) => h('label', label,
    h('select', { onchange: e => { location.hash = other === 'b' ? `#/h2h/${e.target.value}/${B.slug}` : `#/h2h/${A.slug}/${e.target.value}`; } },
      byName.map(p => h('option', { value: p.slug, selected: p.slug === cur.slug }, p.name))));
  main.append(h('section.pagehead', h('h1', 'Head-to-head'), h('p.lede', 'Win chance if the two played today, at a neutral venue.')),
    h('div.picks', select('Player one', A, 'b'), h('span.vs', 'vs'), select('Player two', B, 'a')));
  if (A.slug === B.slug) { main.append(h('p.empty', 'Pick two different players.')); return; }

  const [mu, ca, cb] = await Promise.all([getJSON(`data/matchup/${A.slug}.json`),
    getJSON(`data/player/${A.slug}.json`), getJSON(`data/player/${B.slug}.json`)]);
  const hit = mu && mu.vs.find(v => v.slug === B.slug);
  if (!hit) { main.append(h('p.empty', 'No chance available for this pair.')); return; }
  const pa = hit.p, fav = pa >= 0.5 ? A : B, fp = Math.round(Math.max(pa, 1 - pa) * 100);
  const card = (p, c) => {
    const f = [...((c && c.form) || [])].reverse().slice(0, 5);
    return h('div', h('b', p.name), h('div.s', `Rating ${Math.round(p.elo)} · #${state.rank.get(p.slug)}`),
      h('div.chips5', { 'aria-label': 'Last five results, newest first' }, f.map(x => h(`span.${x.won ? 'w' : 'l'}`, x.won ? 'W' : 'L'))),
      h('div.s', { style: { fontSize: '12px', marginTop: '6px' } }, 'Last five, newest first'));
  };
  main.append(h('section.h2h',
    h('div.h2h-top',
      h('div', h('a', { href: `#/p/${A.slug}` }, A.name), h('div.big.num', pct(pa))),
      h('div.vs', 'vs'),
      h('div.r', h('a', { href: `#/p/${B.slug}` }, B.name), h('div.big.num', pct(1 - pa)))),
    h('div.split', h('i', { style: { width: (pa * 100).toFixed(1) + '%' } }), h('i')),
    h('p', fp === 50 ? 'Even.' : `${fav.name} is favoured, ${fp}% to ${100 - fp}%.`),
    h('div.share', copyButton('link', 'Copy link', `#/h2h/${A.slug}/${B.slug}`)),
    h('div.cards', card(A, ca), card(B, cb))));
}

// ---------------------------------------------------------------- track record

async function renderRecord(main, year) {
  const rec = await getJSON('data/record.json');
  if (!rec || !rec.length) { main.append(h('section.pagehead', h('h1', 'Track record'), h('p.empty', 'Not available yet.'))); return; }
  const S = rec.find(s => s.season === year) || rec[0];
  main.append(h('section.rec-head',
    h('div', h('h1', 'Track record'), h('p.lede', 'All chances were set before each match, using earlier results only.'),
      h('div.seasons', rec.map(s => h('button', { type: 'button', 'aria-pressed': String(s === S), onclick: () => { location.hash = `#/record/${s.season}`; } }, s.season)))),
    h('div', h('div.big.num', S.n ? `${Math.round(100 * S.hit / S.n)}%` : '–'),
      h('div.s', `Favourite won, ${S.n.toLocaleString('en')} matches in ${S.season}`))));
  const cal = h('section', h('h2', 'Predicted vs actual'),
    h('p', "Matches grouped by the favourite's chance. Grey band: predicted range. Black line: how often the favourite won."),
    S.bins.filter(b => b.n).map(b => {
      const act = b.fav_won / b.n;
      return h('div.cal', h('span', `Favourite at ${b.lo}–${b.hi}%`),
        h('div.t', h('div.band', { style: { left: (b.lo - 50) * 2 + '%', width: (b.hi - b.lo) * 2 + '%' } }),
          h('div.mark', { style: { left: `calc(${Math.max(0, Math.min(100, (act * 100 - 50) * 2)).toFixed(1)}% - 1px)` } })),
        h('span.v', h('b', `${Math.round(act * 100)}%`), h('span', ` won (${b.n})`)));
    }));
  const ups = h('section', h('h2', `Biggest upsets of ${S.season}`), h('p', "The winner's chance before the match."),
    S.upsets.map(u => h('a.rw.ups', { href: `#/t/${u.slug}` },
      h('div', h('div', h('b', u.winner), ` beat ${u.loser}`),
        h('div.s', `${u.tournament} · ${(ROUND_NAME[u.round] || u.round).toLowerCase()}${u.score ? ' · ' + u.score : ''}`)),
      h('div.p', pct(u.p), h('small', "winner's chance")))));
  main.append(h('div.rec-cols', cal, ups));
  const tours = state.index.filter(t => t.date.startsWith(S.season) && t.summary && t.summary.n).reverse();
  main.append(h('section', { style: { paddingTop: '30px' } },
    h('h2', 'By tournament ', h('span', { style: { fontWeight: 400, fontSize: '13px', color: 'var(--mut)' } }, 'favourite won')),
    h('div.bytour', tours.map(t => h('a.rw', { href: `#/t/${t.slug}` }, h('span', t.name),
      h('div.rbar', h(`i.tier-${t.tier}${t.kind ? '.kind-' + t.kind : ''}`, { style: { width: Math.round(100 * t.summary.hit / t.summary.n) + '%' } })),
      h('span.num', `${t.summary.hit}/${t.summary.n}`))))));
}

// ---------------------------------------------------------------- search

function initSearch() {
  const input = $('#q'), list = $('#qlist');
  let items = [], active = -1;
  const close = () => { list.hidden = true; list.textContent = ''; active = -1; input.setAttribute('aria-expanded', 'false'); };
  const go = it => { close(); input.value = ''; input.blur(); location.hash = it.href; };
  const paint = () => {
    list.textContent = '';
    items.forEach((it, i) => list.append(h('button', { type: 'button', role: 'option', 'aria-selected': String(i === active),
      onmousedown: e => { e.preventDefault(); go(it); } }, h('span', it.label), h('span.k', it.kind))));
  };
  input.addEventListener('input', () => {
    const q = input.value.trim().toLowerCase();
    if (q.length < 2) { close(); return; }
    // A word that starts with the query beats a match mid-word: "sen" is
    // Lakshya Sen before Viktor Axelsen.
    const score = name => { const l = name.toLowerCase(); return l.startsWith(q) ? 0 : l.includes(' ' + q) ? 1 : 2; };
    const ps = state.players.filter(p => p.name.toLowerCase().includes(q))
      .sort((x, y) => score(x.name) - score(y.name)).slice(0, 6)
      .map(p => ({ label: p.name, kind: 'Player', href: `#/p/${p.slug}` }));
    const ts = state.index.filter(t => t.name.toLowerCase().includes(q) || (t.host || '').toLowerCase().includes(q)).slice(0, 6)
      .map(t => ({ label: t.name, kind: tierName(t), href: `#/t/${t.slug}` }));
    items = [...ps, ...ts];
    active = items.length ? 0 : -1;
    if (!items.length) { list.textContent = ''; list.append(h('div.empty', { style: { padding: '8px 12px' } }, 'No matches.')); }
    else paint();
    list.hidden = false;
    input.setAttribute('aria-expanded', 'true');
  });
  input.addEventListener('keydown', e => {
    if (list.hidden || !items.length) { if (e.key === 'Escape') close(); return; }
    if (e.key === 'ArrowDown' || e.key === 'ArrowUp') {
      e.preventDefault();
      active = (active + (e.key === 'ArrowDown' ? 1 : -1) + items.length) % items.length;
      paint();
    } else if (e.key === 'Enter' && active >= 0) { e.preventDefault(); go(items[active]); }
    else if (e.key === 'Escape') close();
  });
  input.addEventListener('blur', () => setTimeout(close, 120));
}

// ---------------------------------------------------------------- routing

let route = { view: 'home', args: [] };
let renderSeq = 0;

async function render() {
  const seq = ++renderSeq;
  const main = h('main', { id: 'main' });
  const { view, args } = route;
  for (const a of document.querySelectorAll('[data-nav]')) {
    const on = a.dataset.nav === view || (a.dataset.nav === 'tournaments' && view === 't')
      || (a.dataset.nav === 'players' && view === 'player');
    if (on) a.setAttribute('aria-current', 'page'); else a.removeAttribute('aria-current');
  }
  if (view === 'home') renderHome(main);
  else if (view === 'tournaments') renderList(main, args[0]);
  else if (view === 't') renderTournament(main);
  else if (view === 'players') renderPlayers(main);
  else if (view === 'player') await renderPlayer(main, args[0]);
  else if (view === 'h2h') await renderH2H(main, args[0], args[1]);
  else if (view === 'record') await renderRecord(main, args[0]);
  if (seq !== renderSeq) return;         // a newer navigation won the race
  $('#main').replaceWith(main);
  document.title = view === 't' && state.doc ? `${state.doc.tournament} · Deuce` : 'Deuce';
}

async function onHash() {
  const parts = location.hash.replace(/^#\/?/, '').split('/').filter(Boolean).map(decodeURIComponent);
  const [kind, a, b, c] = parts;
  const prevView = route.view, prevSlug = state.slug;
  if (kind === 't' && a) {
    route = { view: 't', args: [a] };
    state.tab = b === 'odds' ? 'odds' : 'draw';
    const mi = b === 'm' ? Number(c) : null;
    if (a !== state.slug) {
      state.slug = a; state.doc = null; state.lbMode = 'live';
      // Only fetch shards the index names: a mistyped link should say so,
      // not show up as a failed request.
      state.doc = state.index.some(t => t.slug === a) ? await getJSON(`data/tournament/${a}.json`) : null;
      if (state.slug !== a) return;
    }
    state.selected = mi != null && state.doc && state.doc.matches[mi] ? mi : null;
    state.explicit = state.selected != null;
  } else if (kind === 'tournaments') route = { view: 'tournaments', args: [a] };
  else if (kind === 'players') route = { view: 'players', args: [] };
  else if (kind === 'p' && a) route = { view: 'player', args: [a] };
  else if (kind === 'h2h' || kind === 'matchup') route = { view: 'h2h', args: [a, b] };
  else if (kind === 'record') route = { view: 'record', args: [a] };
  else route = { view: 'home', args: [] };
  const keepScroll = route.view === 't' && prevView === 't' && prevSlug === state.slug;
  await render();
  if (!keepScroll) window.scrollTo(0, 0);
  if (keepScroll && state.selected != null) {
    document.querySelector(`.m[data-mi="${state.selected}"]`)?.scrollIntoView({ block: 'nearest', inline: 'nearest' });
  }
}

// ---------------------------------------------------------------- boot

function initTheme() {
  const isDark = () => (document.documentElement.dataset.theme
    || (matchMedia('(prefers-color-scheme: dark)').matches ? 'dark' : 'light')) === 'dark';
  $('#theme').onclick = () => {
    const next = isDark() ? 'light' : 'dark';
    document.documentElement.dataset.theme = next;
    try { localStorage.setItem('sc-theme', next); } catch (e) { /* private mode */ }
  };
}

async function boot() {
  initTheme();
  const [index, players] = await Promise.all([getJSON('data/tournaments.json'), getJSON('data/players.json')]);
  if (!index) {
    $('#main').replaceChildren(h('p.empty',
      'Could not load data/tournaments.json. Run `make export` first, then serve the site with `make site`.'));
    return;
  }
  state.index = index;
  state.players = (players || []).slice().sort((x, y) => y.elo - x.elo);
  state.players.forEach((p, i) => {
    state.playerBySlug.set(p.slug, p); state.playerByName.set(p.name, p); state.rank.set(p.slug, i + 1);
  });
  initSearch();
  addEventListener('keydown', e => {
    if (e.key === 'Escape' && route.view === 't' && state.explicit) location.hash = `#/t/${state.slug}`;
  });
  addEventListener('hashchange', onHash);
  onHash();
}

boot();
