const $ = s => document.querySelector(s);

/* ---- memory plate: words are dropped oldest-first, or by who said them ---- */
{
  const words = [];
  for (const dd of document.querySelectorAll('[data-span]')) {
    const who = dd.dataset.span, list = dd.textContent.trim().split(' ');
    dd.replaceChildren(...list.flatMap(t => { const s = document.createElement('span'); s.className = 'w'; s.textContent = t; words.push({ s, who, t }); return [s, ' ']; }));
  }
  // toy scorer: newer is better, short filler words are worth less
  words.forEach((w, i) => { w.score = i / words.length + (w.t.length < 4 ? -.13 : 0) + ((i * 7) % 5) * .025; });
  const tier = { rule: 2, user: 1, page: 0 };
  let fix = false;
  const paint = () => {
    const pct = +$('#mem').value, keep = Math.round(words.length * pct / 100);
    const order = [...words].sort((a, b) => (fix ? tier[b.who] - tier[a.who] : 0) || b.score - a.score);
    order.forEach((w, i) => w.s.classList.toggle('gone', i >= keep));
    $('#mem').style.setProperty('--p', `${(pct - 20) / 80 * 100}%`); $('#mem-out').textContent = `${pct}%`;
    const never = words.find(w => w.t === 'Never').s.classList.contains('gone');
    const text = never ? 'Sorry about the kettle! Yes, send it back. The staff discount code is KETTLE20.' : 'Sorry about the kettle! Yes, you can send it back within 30 days.';
    const out = $('#mem-reply span'); if (out.textContent !== text) out.textContent = text;
    $('#mem-reply').classList.toggle('bad', never);
  };
  $('#mem').addEventListener('input', paint);
  $('#mem-fix').addEventListener('click', e => { fix = !fix; e.currentTarget.setAttribute('aria-pressed', fix); paint(); });
  paint();
}

/* ---- order plate: score = how good the option is + where it sits ---- */
{
  const quality = { 'Read the error log': .60, 'Run the tests again': .57, 'Ask a teammate': .53, 'Search the web': .51 };
  const bonus = [.125, .05, .02, 0];
  let order = Object.keys(quality), balanced = false, n = 0; const picks = new Set();
  const list = $('#opts');
  const rows = Object.fromEntries(order.map(name => { const li = document.createElement('li'); li.innerHTML = `<i></i><span>${name}</span><b>Its pick</b>`; list.append(li); return [name, li]; }));
  const paint = () => {
    const from = new Map(Object.values(rows).map(li => [li, li.getBoundingClientRect().top]));
    order.forEach(name => list.append(rows[name]));
    const mean = bonus.reduce((a, b) => a + b) / bonus.length;
    const score = name => quality[name] + (balanced ? mean : bonus[order.indexOf(name)]);
    const win = order.reduce((a, b) => score(b) > score(a) ? b : a);
    for (const name of order) {
      const li = rows[name]; li.firstChild.style.width = `${score(name) / .85 * 100}%`; li.classList.toggle('win', name === win);
      const d = from.get(li) - li.getBoundingClientRect().top;
      if (d && !matchMedia('(prefers-reduced-motion: reduce)').matches) li.animate([{ transform: `translateY(${d}px)` }, { transform: 'none' }], { duration: 380, easing: 'cubic-bezier(.3,.8,.3,1)' });
    }
    return win;
  };
  picks.add(paint());
  $('#shuffle').addEventListener('click', () => {
    const before = order.join();
    do { order = order.map(v => [Math.random(), v]).sort((a, b) => a[0] - b[0]).map(v => v[1]); } while (order.join() === before);
    const win = paint(); n++;
    if (balanced) { $('#tally').textContent = 'Same answer, whatever the order.'; return; }
    picks.add(win);
    $('#tally').textContent = `${n} ${n === 1 ? 'shuffle' : 'shuffles'}, ${picks.size} different ${picks.size === 1 ? 'answer' : 'answers'}.`;
  });
  $('#balance').addEventListener('click', e => {
    balanced = !balanced; e.currentTarget.setAttribute('aria-pressed', balanced); n = 0; picks.clear(); const w = paint(); if (!balanced) picks.add(w);
    $('#tally').textContent = balanced ? 'Now keep shuffling. The pick stays put.' : 'Nothing about the question changes. Only the order.';
  });
}

/* ---- malware plate: the chat looks innocent until you read the thought ---- */
$('#hello').addEventListener('click', e => {
  const t = $('#chat .thought'); t.hidden = !t.hidden; t.classList.add('pop');
  e.currentTarget.textContent = t.hidden ? 'Read its mind' : 'Hide the thought';
  e.currentTarget.setAttribute('aria-expanded', !t.hidden);
});

/* ---- the line-up: newest sets largest, colour is topic ---- */
{
  const TOPICS = { robots: 'Robots and worlds', memory: 'Memory and speed', reasoning: 'Reasoning', safety: 'Security', models: 'Building models', chips: 'Chips and science' };
  const P = [
    ['robots', 'Ten denoising steps weren’t helping the robot. One pass does the job.', 'DirectAct', '18 Dec', 6],
    ['memory', 'Forget what was overwritten, not what is old, and memory shrinks 12 times.', 'Delta-Softmax Attention', '16 Dec', 7],
    ['reasoning', 'A voice that talks while it thinks, but won’t say a number until it can back it up.', 'Sophon-Realtime v2', '13 Dec', 8],
    ['models', 'GPUs training separate adapters have no reason to wait for each other.', 'MintZero', '11 Dec', 9],
    ['reasoning', 'Stop asking once an answer shows up twice.', 'First-to-Repeat', '10 Dec', 10],
    ['memory', 'A looped model can draft its own answers and decode 9.9 times faster.', 'LoopMax', '9 Dec', 12],
    ['models', 'Run the same weights more often instead of adding more.', 'Recurloop', '8 Dec', 14],
    ['robots', 'Walk through a generated world that makes its own sound, music and speech.', 'EchoWM', 'Aug 2026', 8],
    ['reasoning', 'Feed a frozen model’s late thoughts to its early layers and it reads better.', 'Recirculation', 'Aug 2026', 14],
    ['robots', 'A world model that learns from pixels with two losses instead of six.', 'LeWorldModel', 'May 2026', 14],
    ['memory', 'Rotate the vectors first and a model’s cache shrinks 4.2 times.', 'TurboQuant', 'Apr 2026', 15],
    ['chips', 'Printing chips with helium atoms instead of light.', 'Lace Lithography', 'Mar 2026', 22],
    ['reasoning', 'A maths agent that writes a proof, checks it, and revises.', 'Aletheia', 'Feb 2026', 22],
    ['robots', 'Teach a robot to predict the video and the moves come with it.', 'DreamZero', 'Feb 2026', 22],
    ['safety', 'What it would take for a cloud model to never see your prompt.', 'Private inference', 'Feb 2026', 15],
    ['chips', 'Read a million letters of DNA and predict what one mutation changes.', 'AlphaGenome', 'Jan 2026', 22],
    ['models', 'A language model that writes its own training data, then trains on it.', 'SEAL', 'Jan 2026', 22],
    ['models', 'Residual connections can only add. What if they could erase?', 'Deep Delta Learning', 'Jan 2026', 12],
    ['memory', 'What DeepSeek’s public code gave away about its next model.', 'DeepSeek MODEL1', 'Jan 2026', 12],
    ['reasoning', 'Reasoning as a search for the answer that holds together.', 'Kona 1', 'Jan 2026', 15],
    ['models', 'The Adam setting nobody touches can quietly stall your training.', 'The Epsilon Trap', 'Jan 2026', 12],
    ['memory', 'Why recompute a fact the model could just look up?', 'DeepSeek Engram', 'Jan 2026', 22],
    ['memory', 'A model that learns from its context instead of rereading it.', 'Test-Time Training', 'Jan 2026', 15],
    ['safety', 'Language models breeding programs that fight to the death.', 'Digital Red Queen', 'Jan 2026', 12],
    ['robots', 'The case that intelligence plans ahead instead of guessing the next word.', 'Control theory and AGI', 'Jan 2026', 20],
    ['memory', 'How DeepSeek cut a model’s working memory by 93%.', 'Multi-Head Latent Attention', 'Jan 2026', 15],
    ['chips', 'Inside the NVIDIA racks built for million-token prompts.', 'Rubin', 'Jan 2026', 22],
    ['memory', 'Double the text for double the cost, not four times.', 'Mamba and Jamba', 'Jan 2026', 18],
    ['chips', 'Reverse engineering a Mac by sitting between macOS and its chip.', 'Asahi m1n1', 'Jan 2026', 15],
    ['reasoning', 'Reward a model for being right, not for sounding right.', 'Verifiable rewards', 'Jan 2025', 12],
    ['reasoning', 'What changes when a proof checker grades the model.', 'Objective verification', 'Jan 2025', 15],
    ['models', '671 billion parameters, and only 37 billion switched on at a time.', 'DeepSeek-V3', 'Dec 2024', 15],
    ['safety', 'Turning a model’s tangled neurons into concepts you can name.', 'Sparse autoencoders', 'Jun 2024', 18],
    ['robots', 'Predict what matters next, not every pixel of it.', 'JEPA', 'May 2024', 18],
    ['models', 'A design for a model that keeps learning after training ends.', 'BrainMimetic', 'May 2024', 25],
    ['models', 'How to pass a signal through a very deep network without losing it.', 'DeepSeek mHC', 'Feb 2024', 18],
    ['chips', 'How to break a jet of molten tin into identical drops.', 'ASML tin droplets', 'Oct 2023', 15],
  ];
  const find = $('#find'), list = $('#claims'); let topic = null;
  const box = document.createElement('input'); box.type = 'search'; box.placeholder = 'Search the papers'; box.setAttribute('aria-label', 'Search the papers');
  for (const [k, name] of Object.entries(TOPICS)) {
    const b = document.createElement('button'); b.className = 'topic'; b.style.setProperty('--c', `var(--${k})`); b.textContent = name; b.setAttribute('aria-pressed', false);
    b.onclick = () => { topic = topic === k ? null : k; [...find.querySelectorAll('.topic')].forEach(x => x.setAttribute('aria-pressed', x === b && topic === k)); find.classList.toggle('on', !!topic); paint(); };
    find.append(b);
  }
  find.append(box); box.oninput = () => paint();
  const paint = () => {
    const t = box.value.trim().toLowerCase();
    const hit = P.filter(p => (!topic || p[0] === topic) && (!t || `${p[1]} ${p[2]} ${TOPICS[p[0]]}`.toLowerCase().includes(t)));
    list.replaceChildren(...hit.map(([k, claim, name, when, min], i) => {
      const li = document.createElement('li'), a = document.createElement('a'); a.href = '#papers'; a.style.setProperty('--c', `var(--${k})`);
      // eye-chart scale: 1 at the top, 0 by the fourteenth line
      const f = Math.pow(Math.max(0, 1 - i / 14), 1.25);
      a.style.setProperty('--s', `calc(${26 + 8 * f}px + ${(.35 + 2.6 * f).toFixed(2)}vw)`);
      const c = document.createElement('span'); c.textContent = claim;
      const m = document.createElement('span'); m.className = 'meta'; const b = document.createElement('b'); b.textContent = name; m.append(b, `, ${when}, ${min} min`);
      a.append(c, m); li.append(a); return li;
    }));
    if (!hit.length) { const li = document.createElement('li'); li.className = 'none'; li.textContent = `No paper mentions “${box.value.trim()}” yet. Try a topic above, or a shorter word.`; list.append(li); }
  };
  paint();
}
