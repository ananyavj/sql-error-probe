const $ = id => document.getElementById(id);
const make = (tag, props = {}, ...children) => {
  const node = Object.assign(document.createElement(tag), props);
  node.append(...children);
  return node;
};

/* ---------- The chart: doubt at each piece of the query, drawn above the query itself ---------- */
let usual = 0, drawn = 0;
const CLAUSE = /(?=\b(?:FROM|(?:INNER |LEFT |CROSS )?JOIN|ON|WHERE|GROUP BY|HAVING|ORDER BY|LIMIT|UNION)\b)/gi;

function chart(box, {tokens, token_doubt, mistake, mistake_label}, animate = true) {
  const text = tokens.join('').replace(/\s/g, ' ').trimEnd();
  const width = box.clientWidth || document.documentElement.clientWidth;
  const edge = width > 900 ? Math.max(60, (width - 1160) / 2) : 20;
  const size = width > 900 ? 22.5 : 15, step = size * 0.6;
  const fits = Math.max(12, Math.floor((width - 2 * edge) / step));

  const lines = [];
  for (let from = text.length - text.trimStart().length; from < text.length;) {
    let to = Math.min(text.length, from + fits);
    if (to < text.length) {
      // Break before a clause if there is a good place for it, otherwise at a space.
      const starts = [...text.matchAll(CLAUSE)].map(m => m.index).filter(i => i > from + fits * 0.45 && i <= to && text[i - 1] === ' ');
      const space = text.lastIndexOf(' ', to);
      if (starts.length) to = starts.at(-1);
      else if (space > from) to = space + 1;
    }
    lines.push([from, to]);
    from = to;
  }
  const points = [];
  let at = 0;
  tokens.forEach((t, i) => {
    const lead = t.length - t.trimStart().length;
    points.push([(at + lead + at + t.length) / 2, token_doubt[i]]);
    at += t.length;
  });
  const wrongFrom = mistake ? text.indexOf(mistake) : -1, wrongTo = wrongFrom + (mistake || '').length;

  const rise = width > 900 ? 46 : 30, above = width > 900 ? 150 : 100;
  const strip = size * 2.05, clamp = v => Math.max(-2.4, Math.min(3, v));
  const below = Math.max(width > 900 ? 48 : 30, 16 - clamp(Math.min(...token_doubt)) * rise);
  let y = 0, inside = '', labelled = false;
  const escape = s => s.replace(/[&<>"]/g, c => ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;'}[c]));
  lines.forEach(([from, to], n) => {
    const zero = y + above, top = zero + below, last = n === lines.length - 1;
    const x = c => edge + (c - from) * step;
    const path = points.filter(p => p[0] >= from && p[0] < to).map(p => `${x(p[0]).toFixed(1)},${(zero - clamp(p[1]) * rise).toFixed(1)}`);
    const level = zero - usual * rise;
    inside += `<line x1="${edge}" x2="${width - edge}" y1="${level}" y2="${level}" stroke="#2f5da8" stroke-width="2.5" stroke-dasharray="2 7" stroke-linecap="round"/>`;
    if (n === 0) {
      const w = width > 900 ? 236 : 188, f = width > 900 ? 18 : 14;
      inside += `<rect x="${width - edge - w}" y="${level + 8}" width="${w}" height="${f + 8}" fill="#fcedea"/>` +
        `<text x="${width - edge - 4}" y="${level + 9 + f}" text-anchor="end" font-size="${f}" fill="#2f5da8">Usual level in right answers</text>`;
    }
    inside += `<path class="${animate ? 'draw' : ''}" style="animation-delay:${n * 0.35}s" pathLength="1" d="M${path.join(' L')}" fill="none" stroke="#16181d" stroke-width="3.2" stroke-linejoin="round" stroke-linecap="round"/>`;
    inside += `<rect x="0" y="${top}" width="${width}" height="${strip}" fill="#fff"/>` +
      `<text class="code" x="${edge}" y="${top + strip * 0.64}" font-size="${size}">${escape(text.slice(from, to).trimEnd())}</text>`;
    y = top + strip;
    const a = Math.max(from, wrongFrom), b = Math.min(to, wrongTo);
    if (wrongFrom >= 0 && a < b) {
      inside += `<rect x="${x(a) - 2}" y="${y - 6}" width="${(b - a) * step + 2}" height="5" fill="#b3261e"/>`;
      if (b === wrongTo && mistake_label && !labelled) {
        const f = width > 900 ? 18 : 14, room = Math.floor((width - 2 * edge) / (f * 0.54));
        const rows = mistake_label.split(' ').reduce((l, w) => (l.at(-1) + ' ' + w).length <= room ? [...l.slice(0, -1), (l.at(-1) + ' ' + w).trim()] : [...l, w], ['']);
        const start = Math.max(edge, Math.min(x(a), width - edge - Math.max(...rows.map(w => w.length)) * f * 0.54));
        rows.forEach((w, k) => inside += `<text x="${start}" y="${y + (f + 5) * (k + 1) + 5}" font-size="${f}" fill="#b3261e">${escape(w)}</text>`);
        labelled = true;
        y += last || width <= 900 ? (f + 5) * rows.length + 19 : 0;
      }
    }
    if (last && !labelled) y += 14;
  });
  const id = ++drawn;                       // every chart needs its own pattern names
  const mean = token_doubt.reduce((s, v) => s + v, 0) / token_doubt.length;
  box.innerHTML = `<svg class="chart" viewBox="0 0 ${width} ${y}" height="${y}" role="img" aria-label="Doubt along the query. It is ${mean > usual ? 'above' : 'below'} the usual level on average. The query is: ${escape(text)}">
    <defs><pattern id="fine${id}" width="12" height="12" patternUnits="userSpaceOnUse"><path d="M12 0H0V12" fill="none" stroke="#f3cfc9"/></pattern>
    <pattern id="bold${id}" width="60" height="60" patternUnits="userSpaceOnUse"><path d="M60 0H0V60" fill="none" stroke="#e5a79e" stroke-width="1.4"/></pattern></defs>
    <rect width="${width}" height="${y}" fill="url(#fine${id})"/><rect width="${width}" height="${y}" fill="url(#bold${id})"/>${inside}</svg>`;
}

const shown = new Map();                    // charts on the page, redrawn when the width changes
function draw(box, data) { shown.set(box, data); chart(box, data); }
let width = innerWidth;
addEventListener('resize', () => {
  if (innerWidth === width) return;
  width = innerWidth;
  for (const [box, data] of shown) if (box.isConnected && box.clientWidth) chart(box, data, false);
});

/* ---------- Tabs ---------- */
const tabs = [...document.querySelectorAll('[role=tab]')];
function open(tab, focus) {
  for (const t of tabs) {
    const on = t === tab;
    t.setAttribute('aria-selected', on);
    t.tabIndex = on ? 0 : -1;
    $(t.getAttribute('aria-controls')).hidden = !on;
  }
  if (focus) tab.focus();
  for (const [box, data] of shown) if (box.clientWidth) chart(box, data, false);
}
tabs.forEach((t, i) => {
  t.onclick = () => open(t);
  t.onkeydown = e => {
    const move = {ArrowRight: 1, ArrowLeft: -1}[e.key];
    if (move) open(tabs[(i + move + tabs.length) % tabs.length], true);
  };
});

/* ---------- What the doubt means, in words ---------- */
const two = v => (Math.round(v * 100 + 1e-9) / 100).toFixed(2);
const percent = v => `${Math.round(v * 100)}%`;
const doubtWords = d => `${d.level === 'High' ? 'Check this query before you use it. ' : d.level === 'Low' ? 'This is not proof that it is right. ' : ''}` +
  `In our test, ${d.wrong} of ${d.of} answers with ${d.level.toLowerCase()} doubt were wrong.`;
const big = (title, ...rest) => make('div', {}, make('b', {className: 'big', textContent: title}), ...rest);

/* ---------- Examples and results come from saved files ---------- */
const saved = await (await fetch('web/data.json')).json();
usual = saved.usual;

function showExample(i) {
  const e = saved.examples[i];
  [...$('list').tBodies[0].rows].forEach((r, n) => n === i ? r.setAttribute('aria-current', 'true') : r.removeAttribute('aria-current'));
  const box = make('div');
  $('example').replaceChildren(make('p', {className: 'asked', textContent: e.question}), box, make('div', {className: 'out'},
    big(e.mark === 'right' ? 'Right' : 'Wrong', e.note), big(`${e.doubt.level} doubt`, e.doubt.above >= 50 ? `More doubt than ${e.doubt.above}% of the test answers.` : `Less doubt than ${100 - e.doubt.above}% of the test answers.`),
    big(`${percent(e.says_yes)} sure`, 'What the model says when asked if its own query is correct.')));
  draw(box, e);
}
$('list').append(make('thead', {}, make('tr', {}, ...['Question', 'Model says it is sure', 'Doubt inside', 'The answer was'].map(t => make('th', {textContent: t, scope: 'col'})))),
  make('tbody', {}, ...saved.examples.map((e, i) => make('tr', {}, make('td', {}, make('button', {textContent: e.question, onclick: () => showExample(i)})),
    make('td', {textContent: percent(e.says_yes)}), make('td', {textContent: e.doubt.level}), make('td', {textContent: e.mark === 'right' ? 'Right' : 'Wrong'})))));
showExample(0);

const {fresh_test: test, learning_from_marks: learn} = saved.results;
const cell = (value, [lo, hi]) => `<td>${two(value)}<small>${two(lo)} to ${two(hi)}</small></td>`;
$('results').innerHTML = `
  <p class="lead narrow">The probe finds silent mistakes better than guessing, even on databases it has never seen. It is not clearly better than simply asking the model.</p>
  <p>A silent mistake is SQL that runs without an error but gives the wrong answer. We tested ${test.answers} answers about five databases that were not used for training. ${test.wrong} were silently wrong.</p>
  <h2>Telling wrong answers from right ones</h2>
  <p>Take one wrong and one right answer at random. The score is how often the wrong one gets more doubt: 0.50 is guessing, 1.00 is perfect.</p>
  <table class="numbers"><thead><tr><th scope="col">Method</th><th scope="col">All answers</th><th scope="col">Within one database</th></tr></thead><tbody>
  ${[['Asking the model', 'Asking the model if it is sure'], ['Simple facts', 'Simple facts, such as the length of the SQL'], ['Probe', 'The probe']].map(([k, name]) =>
    `<tr class="${k === 'Probe' ? 'ours' : ''}"><td>${name}</td>${cell(test.methods[k].overall, test.methods[k].overall_range)}${cell(test.methods[k].inside, test.methods[k].inside_range)}</tr>`).join('')}
  </tbody></table>
  <p class="note">The small numbers are 95% ranges.</p>
  <p>The first column makes the probe look better than it is. Some databases are much harder than others, and just knowing which database a question is about already scores ${two(test['knowing only the database'])}. The second column removes that help. There, the probe and asking the model are about equal.</p>
  <h2>What low, medium and high doubt mean</h2>
  <table class="numbers narrow"><thead><tr><th scope="col">Doubt</th><th scope="col">Answers</th><th scope="col">Were wrong</th></tr></thead><tbody>
  ${test.thirds.map(t => `<tr><td>${t.level}</td><td>${t.of}</td><td>${t.wrong} (${percent(t.wrong / t.of)})</td></tr>`).join('')}</tbody></table>
  <p class="note">High doubt is a useful warning. Low doubt is not a promise. These shares depend on the databases we tested and will differ on yours.</p>
  <h2>Learning from your marks</h2>
  <p>When you mark answers right or wrong, the probe retrains itself for your database. In a simulation on ${learn.databases} databases, 20 marks raised the score on other questions about the same database from ${two(learn.auc['0'])} to ${two(learn.auc['20'])}. It helped in ${learn['better in']} of ${learn.databases}. These were small databases, so this is a promising sign and not proof.</p>
  <h2>What it cannot do</h2>
  <ul><li>It cannot tell you that an answer is right or wrong. It only says how much doubt it finds.</li>
  <li>It does not point to the exact mistake. The line also rises in places where nothing is wrong.</li>
  <li>It misses mistakes the model makes without any doubt. The Examples page shows two.</li>
  <li>It works for one language model, Qwen2.5-Coder 1.5B, and for SQL only.</li></ul>`;

/* ---------- Try it ---------- */
const marks = {};                           // database key -> marks. Kept in this page only.
let known = [], client = null;

const current = () => known.find(d => d.key === $('database').value);
function say(text) { $('message').textContent = text; $('message').hidden = !text; }

function choose() {
  const d = current();
  $('tables').replaceChildren(...d.tables.map(t => make('p', {}, make('b', {textContent: t.name}), make('br'), t.columns.join(', '))));
  $('suggest').replaceChildren(...(d.ask.length ? ['Try one of these:', ...d.ask.map(q => make('button', {type: 'button', textContent: q, onclick: () => { $('question').value = q; $('question').focus(); }}))] : []));
  $('question').placeholder = 'Ask in plain English';
}
function list(pick) {
  $('database').replaceChildren(...known.map(d => make('option', {value: d.key, textContent: d.name})));
  if (pick) $('database').value = pick;
  choose();
}
function toggle(button, box, words) {
  button.onclick = () => {
    box.hidden = !box.hidden;
    button.setAttribute('aria-expanded', !box.hidden);
    button.textContent = words[box.hidden ? 0 : 1];
    if (box === $('own-box')) { $('go').textContent = box.hidden ? 'Ask' : 'Check'; if (!box.hidden) $('sql').focus(); }
  };
}
toggle($('show-tables'), $('tables'), ['See the tables', 'Hide the tables']);
toggle($('own'), $('own-box'), ['Use my own SQL instead (experimental)', 'Let the model write the SQL']);
$('database').onchange = choose;

function markRow(key, state) {
  const mine = marks[key] ??= [];
  let entry = null;
  const count = make('div');
  const tell = () => {
    count.replaceChildren(`${mine.length} ${mine.length === 1 ? 'mark' : 'marks'} for this database.`, make('br'),
      mine.length ? 'Your next answers will use them.' : 'In our simulation, about 20 made a difference.');
    if (mine.length) count.append(' ', make('button', {type: 'button', className: 'link', textContent: 'Forget them', onclick: () => { mine.length = 0; entry = null; buttons.forEach(b => b.setAttribute('aria-pressed', false)); tell(); }}));
  };
  const buttons = [['Right', false], ['Wrong', true]].map(([name, wrong]) => make('button', {type: 'button', textContent: name, onclick() {
    if (!entry) mine.push(entry = {state});
    entry.wrong = wrong;
    buttons.forEach(b => b.setAttribute('aria-pressed', b === this));
    tell();
  }}));
  buttons.forEach(b => b.setAttribute('aria-pressed', false));
  tell();
  return make('div', {className: 'mark'}, make('div', {}, make('strong', {textContent: 'Was this query right?'}), make('br'), 'Your mark teaches the doubt score about this database. Marks stay in this page and are gone when you close it.'),
    make('div', {className: 'choice'}, ...buttons), count);
}

function returned(r) {
  if (r.error) return big('It did not run', r.error);
  const holder = make('div', {}, make('b', {textContent: r.rows.length ? 'What the query returned' : 'The query returned nothing'}));
  if (!r.rows.length) { holder.append(make('p', {className: 'note', textContent: 'That can be correct, or it can mean the query looks for something that is not there.'})); return holder; }
  holder.append(make('div', {className: 'scroll'}, make('table', {className: 'rows'}, make('thead', {}, make('tr', {}, ...r.columns.map(c => make('th', {textContent: c, scope: 'col'})))),
    make('tbody', {}, ...r.rows.slice(0, 6).map(row => make('tr', {}, ...row.map(v => make('td', {textContent: v}))))))));
  if (r.rows.length > 6) holder.append(make('p', {className: 'note', textContent: `Showing 6 of ${r.more ? 'more than ' : ''}${r.rows.length} rows.`}));
  return holder;
}

$('form').onsubmit = async event => {
  event.preventDefault();
  const question = $('question').value.trim(), own = !$('own-box').hidden, sql = own ? $('sql').value.trim() : '';
  if (!question) { say('Type a question first.'); return $('question').focus(); }
  if (own && !sql) { say('Paste your SQL first.'); return $('sql').focus(); }
  const key = $('database').value;
  $('go').disabled = true;
  say(own ? 'Reading your SQL.' : 'The model is writing the SQL. The first question can take a minute.');
  try {
    if (!client) {
      const {Client} = await import('./gradio-client.js');
      client = await Client.connect(location.origin);
    }
    const out = (await client.predict('/ask', {database: key, question, own_sql: sql, marks: marks[key] || []})).data[0];
    if (out.problem) return say(out.problem);
    say('');
    const box = make('div');
    $('answer').replaceChildren(make('p', {className: 'asked', textContent: question}), box, make('div', {className: 'out'},
      big(`${out.doubt.level} doubt`, doubtWords(out.doubt), ...(out.marks_used ? [make('p', {className: 'note', textContent: `Adjusted using your ${out.marks_used} ${out.marks_used === 1 ? 'mark' : 'marks'}.`})] : [])),
      big(`${percent(out.says_yes)} sure`, own ? 'What the model says when asked if your query is correct.' : 'What the model says when asked if its own query is correct.'),
      returned(out.result)), markRow(key, out.state));
    draw(box, out);
  } catch (error) {
    const text = String(error?.message || error);
    say(/quota/i.test(text) ? 'The free GPU time for today is used up. Please try again tomorrow, or look at the Examples.' : 'Something went wrong on the server. Please try again in a moment.');
    console.error(error);
  } finally { $('go').disabled = false; }
};

$('attach').onclick = () => $('attach-dialog').showModal();
$('cancel').onclick = () => $('attach-dialog').close();
$('choose').onclick = () => { $('attach-dialog').close(); $('file').click(); };
$('file').onchange = async () => {
  const file = $('file').files[0];
  $('file').value = '';
  if (!file) return;
  if (file.size > 20 * 1024 * 1024) return say('This file is over 20 MB. Please use a smaller one.');
  say(`Attaching ${file.name}.`);
  const body = new FormData();
  body.append('file', file);
  try {
    const reply = await fetch('attach', {method: 'POST', body}), d = await reply.json();
    if (!reply.ok) return say(d.problem || 'This file could not be attached.');
    known.push(d);
    list(d.key);
    $('answer').replaceChildren();
    say(`${d.name} is ready. Ask a question about it.`);
    $('question').value = '';
    $('question').focus();
  } catch { say('This file could not be attached. Please try again.'); }
};

try {
  known = await (await fetch('databases')).json();
  list();
  $('question').value = known[0].ask[1];
} catch { say('The server is not answering. The Examples and Results pages still work.'); }

// Before anything is asked, show one real example so the chart is not a mystery.
if (!$('answer').children.length) {
  const box = make('div');
  $('answer').append(make('p', {className: 'asked', textContent: `An example from our test: ${saved.examples[0].question}`}), box, make('div', {className: 'out'},
    big('Wrong', 'The query ran without an error and returned the wrong clients.'), big(`${percent(saved.examples[0].says_yes)} sure`, 'What the model said when asked if its own query was correct.'),
    big(`${saved.examples[0].doubt.level} doubt`, 'What the probe found inside the model. The black line shows it at each piece of the query.')));
  draw(box, saved.examples[0]);
}
