/* The Fermata opener. A two-link arm that holds out its gripper.
   mode "clock": it leaves when the dial on its shoulder fills, whether or not you came.
   mode "watch": the dial becomes an eye, and it holds until the block arrives. */
(() => {
  const NS = 'http://www.w3.org/2000/svg';
  const still = matchMedia('(prefers-reduced-motion: reduce)').matches;
  const el = (n, a = {}, p) => { const e = document.createElementNS(NS, n); for (const k in a) e.setAttribute(k, a[k]); p && p.append(e); return e; };
  const clamp = (v, a, b) => Math.max(a, Math.min(b, v));

  const COPY = {
    wait:   ['Hand the robot the block. Take your time.', 'Drag the white block into the gripper whenever you’re ready.', ['hand']],
    left:   ['It left without you.', 'It had learned how long a handover usually takes, not how to tell when you’re ready. When a partner pauses, a leading robot policy goes from 46% success to 10%.', ['again', 'watch']],
    quick:  ['You made it. Now try being late.', 'On time, this robot looks perfectly capable. The dial on its shoulder is the only thing it was checking.', ['again', 'watch']],
    watch:  ['This one keeps an eye on you.', 'Same arm, same skill. It holds still until you’re ready, so leave it hanging as long as you like.', ['hand']],
    waited: ['It knew what to do. It didn’t know when.', 'Held still until its partner was ready, the same policy got its full 46% back. Nothing was wrong with its skills.', ['clock', 'watch']],
  };
  const PILL = { hand: 'Hand it over', again: 'Try again', watch: 'Try one that watches you', clock: 'Back to the impatient one' };

  function init(root) {
    const svg = root.querySelector('.scene');
    const [h, p, acts] = ['[data-h]', '[data-p]', '[data-acts]'].map(s => root.querySelector(s));
    const paper = getComputedStyle(root).getPropertyValue('--c').trim() || '#FFC400';
    const speaks = Boolean(p);

    const g = el('g', {}, svg);
    const base = el('path', {}, g), l1 = el('path', {}, g), l2 = el('path', {}, g);
    const jS = el('circle', {}, g), dialBg = el('circle', { fill: paper }, g), dial = el('path', {}, g), pupil = el('circle', {}, g);
    const jE = el('circle', {}, g), pinE = el('circle', { fill: paper }, g);
    const block = el('rect', { class: 'block hop', fill: '#fff', rx: 5 }, svg);
    const hand = el('g', {}, svg), palm = el('path', {}, hand), f1 = el('path', {}, hand), f2 = el('path', {}, hand);
    const jW = el('circle', {}, svg), pinW = el('circle', { fill: paper }, svg);

    let W, H, u, bx, sy, B, L1, L2, G, home;
    let q = null, state = 'reach', mode = 'clock', clock = 0, open = 1, grip = 0, first = true;
    let pos = { x: 0, y: 0 }, vy = 0, drag = null, auto = 0, attached = false, seen = true, timer = 0;

    function size() {
      const r = root.getBoundingClientRect(); W = r.width; H = r.height;
      const phone = W <= 860;
      u = phone ? clamp(W / 700, .5, .68) : Math.min(W / 1440, H / 860) * 1.12;
      bx = W * (phone ? .44 : .675); B = Math.max(84 * u, 50);
      sy = H - 74 * u; L1 = 285 * u; L2 = 255 * u; G = 92 * u;
      home = { x: Math.min(bx + 385 * u, W - B * .72), y: H - B / 2 };
      svg.setAttribute('viewBox', `0 0 ${W} ${H}`);
      block.setAttribute('width', B); block.setAttribute('height', B);
      if (!attached && !drag) pos = { ...home };
      const s = 78 * u;
      base.setAttribute('d', `M${bx - s * 1.5} ${H}L${bx - s} ${sy}H${bx + s}L${bx + s * 1.5} ${H}Z`);
      if (q) draw();
    }

    // inverse kinematics; the elbow always points up
    function solve(tx, ty, a) {
      const wx = tx - G * Math.cos(a) - bx, wy = ty - G * Math.sin(a) - sy;
      const d = clamp(Math.hypot(wx, wy), Math.abs(L1 - L2) + 1, L1 + L2 - 1);
      const k = Math.acos(clamp((L1 * L1 + d * d - L2 * L2) / (2 * L1 * d), -1, 1));
      const e = Math.acos(clamp((L1 * L1 + L2 * L2 - d * d) / (2 * L1 * L2), -1, 1));
      const side = wx >= 0 ? 1 : -1, t = Math.atan2(wy, wx);
      let q1 = t - side * k; if (q1 > Math.PI / 2) q1 -= 2 * Math.PI;
      return [q1, side * (Math.PI - e), a];
    }
    const reachTip = () => ({ x: Math.min(bx + 318 * u, W - B * .75), y: H - 318 * u });
    function goal() {
      if (state === 'reach' || state === 'wait' || state === 'grab' || state === 'snap') {
        const t = reachTip();
        if (mode === 'watch' && state === 'wait') { t.x += clamp((pos.x - t.x) * .3, -46 * u, 30 * u); t.y += clamp((pos.y - t.y) * .3, -50 * u, 70 * u); }
        return solve(t.x, t.y, 0);
      }
      if (state === 'rest') return solve(bx - 150 * u, H - 330 * u, 2.5);
      return solve(bx - 236 * u, H - B / 2 - 4 * u, Math.PI / 2 + .12);
    }
    function joints() {
      const ex = bx + L1 * Math.cos(q[0]), ey = sy + L1 * Math.sin(q[0]);
      const a = q[0] + q[1], wx = ex + L2 * Math.cos(a), wy = ey + L2 * Math.sin(a);
      return { ex, ey, wx, wy, tx: wx + G * Math.cos(q[2]), ty: wy + G * Math.sin(q[2]) };
    }
    const limb = (x1, y1, r1, x2, y2, r2) => {
      const d = Math.hypot(x2 - x1, y2 - y1) || 1, nx = -(y2 - y1) / d, ny = (x2 - x1) / d;
      return `M${x1 + nx * r1} ${y1 + ny * r1}L${x2 + nx * r2} ${y2 + ny * r2}A${r2} ${r2} 0 0 0 ${x2 - nx * r2} ${y2 - ny * r2}L${x1 - nx * r1} ${y1 - ny * r1}Z`;
    };
    const circ = (c, x, y, r) => { c.setAttribute('cx', x); c.setAttribute('cy', y); c.setAttribute('r', Math.max(r, 0)); };

    function draw() {
      const j = joints();
      l1.setAttribute('d', limb(bx, sy, 60 * u, j.ex, j.ey, 42 * u));
      l2.setAttribute('d', limb(j.ex, j.ey, 40 * u, j.wx, j.wy, 25 * u));
      circ(jS, bx, sy, 80 * u); circ(jE, j.ex, j.ey, 54 * u); circ(pinE, j.ex, j.ey, 19 * u);
      circ(jW, j.wx, j.wy, 31 * u); circ(pinW, j.wx, j.wy, 10 * u);
      const r = 58 * u;
      circ(dialBg, bx, sy, mode === 'clock' && clock >= 1 ? 0 : r);
      if (mode === 'watch') {
        dial.setAttribute('d', ''); const a = Math.atan2(pos.y - sy, pos.x - bx);
        circ(pupil, bx + Math.cos(a) * r * .42, sy + Math.sin(a) * r * .42, r * .48);
      } else {
        circ(pupil, bx, sy, 0);
        const c = Math.min(clock, .9999), t = c * 2 * Math.PI - Math.PI / 2;
        dial.setAttribute('d', c > 0 ? `M${bx} ${sy}V${sy - r}A${r} ${r} 0 ${c > .5 ? 1 : 0} 1 ${bx + r * Math.cos(t)} ${sy + r * Math.sin(t)}Z` : '');
      }
      // gripper, drawn along +x from the wrist
      const T = 25 * u, shut = attached ? B / 2 + T * .5 : 13 * u, gap = shut + (B / 2 + 30 * u - shut) * open;
      hand.setAttribute('transform', `translate(${j.wx} ${j.wy}) rotate(${q[2] * 180 / Math.PI})`);
      const back = G - B / 2 - 22 * u;
      palm.setAttribute('d', `M0 ${-15 * u}H${back}V${-gap - T / 2}H${back + T}V${gap + T / 2}H${back}V${15 * u}H0Z`);
      const F = G + B * .42;
      f1.setAttribute('d', `M${back} ${-gap - T / 2}H${F}L${F + 12 * u} ${-gap + T * .9}H${F - 14 * u}L${F - 22 * u} ${-gap + T / 2}H${back}Z`);
      f2.setAttribute('d', `M${back} ${gap + T / 2}H${F}L${F + 12 * u} ${gap - T * .9}H${F - 14 * u}L${F - 22 * u} ${gap - T / 2}H${back}Z`);
      const ang = attached ? q[2] * 180 / Math.PI : 0;
      block.setAttribute('x', pos.x - B / 2); block.setAttribute('y', pos.y - B / 2);
      block.setAttribute('transform', `rotate(${ang} ${pos.x} ${pos.y})`);
    }

    function say(k) {
      if (!speaks) return;
      const [a, b, c] = COPY[k]; p.textContent = b;
      // one sentence per line, so the headline never breaks mid-thought
      if (h) h.replaceChildren(...a.split(/(?<=\.) /).flatMap(t => { const s = document.createElement('span'); s.textContent = t; return [s, ' ']; }));
      acts.replaceChildren(...c.map((id, i) => {
        const btn = document.createElement('button'); btn.className = 'pill' + (i ? ' alt' : ''); btn.textContent = PILL[id];
        if (id === 'watch' && k === 'waited') btn.textContent = 'Try again';
        btn.onclick = () => id === 'hand' ? (auto = .0001, drag = null) : restart(id === 'watch' ? 'watch' : 'clock');
        return btn;
      }));
      root.dataset.state = k;
    }
    function restart(m) {
      mode = m; clock = 0; attached = false; open = 1; vy = 0; auto = 0; timer = 0; first = false; pos = { ...home }; state = 'reach';
      say(m === 'watch' ? 'watch' : 'wait');
    }
    root.addEventListener('arm:restart', e => restart(e.detail || 'clock'));

    const at = e => { const r = svg.getBoundingClientRect(); return { x: (e.clientX - r.left) * W / r.width, y: (e.clientY - r.top) * H / r.height }; };
    block.addEventListener('pointerdown', e => {
      if (attached) return; e.preventDefault(); block.setPointerCapture(e.pointerId); block.classList.remove('hop');
      const m = at(e); drag = { dx: pos.x - m.x, dy: pos.y - m.y }; auto = 0; vy = 0;
    });
    block.addEventListener('pointermove', e => { if (!drag) return; const m = at(e); pos.x = clamp(m.x + drag.dx, B / 2, W - B / 2); pos.y = clamp(m.y + drag.dy, B / 2, H - B / 2); });
    const drop = () => { drag = null; vy = 0; };
    block.addEventListener('pointerup', drop); block.addEventListener('pointercancel', drop);

    function step(dt) {
      const want = goal(); if (!q) q = still ? want : solve(bx + 250 * u, H - 120 * u, .9);
      let err = 0;
      const speed = state === 'away' || state === 'carry' ? 3.1 : 3.8;
      for (let i = 0; i < 3; i++) {
        const d = want[i] - q[i]; err = Math.max(err, Math.abs(d));
        q[i] += still ? d : clamp(d * (1 - Math.exp(-7 * dt)), -speed * dt, speed * dt);
      }
      const j = joints();
      if (auto && !attached) {
        auto = Math.min(1, auto + dt / .7); const k = auto * auto * (3 - 2 * auto);
        pos.x += (j.tx - pos.x) * k; pos.y += (j.ty - pos.y) * k; if (auto === 1 && state !== 'wait' && state !== 'reach') auto = 0;
      }
      const near = Math.hypot(pos.x - j.tx, pos.y - j.ty) < 58 * u;

      if (state === 'reach' && err < .06) state = 'wait';
      if (state === 'wait') {
        if (near) { state = 'grab'; attached = true; drag = null; auto = 0; timer = 0; }
        else if (mode === 'clock' && (clock += dt / (first ? 5.4 : 4.2)) >= 1) { state = 'snap'; timer = 0; auto = 0; }
      }
      if (state === 'grab' || state === 'snap') {
        open = Math.max(0, open - dt / .22); timer += dt;
        if (timer > .5) { state = state === 'grab' ? 'carry' : 'away'; err = 9; if (state === 'away') say('left'); }
      }
      if ((state === 'carry' || state === 'away') && err < .05) {
        timer = 0; if (state === 'carry') { attached = false; pos.y = H - B / 2; say(mode === 'watch' ? 'waited' : 'quick'); }
        state = 'done';
      }
      if (state === 'done') open = Math.min(1, open + dt / .3);

      if (attached) { pos.x = j.tx; pos.y = j.ty; }
      else if (!drag && !auto && pos.y < H - B / 2) { vy += 3200 * u * dt; pos.y = Math.min(H - B / 2, pos.y + vy * dt); }
      draw();
    }

    let last = 0;
    const loop = t => { const dt = Math.min((t - last) / 1000, .05); last = t; if (seen && !document.hidden) step(dt); requestAnimationFrame(loop); };
    new IntersectionObserver(e => { seen = e[0].isIntersecting; }, { threshold: .35 }).observe(root);
    new ResizeObserver(size).observe(root);
    size(); say('wait');
    document.fonts.ready.then(() => requestAnimationFrame(t => { last = t; loop(t); }));
    root.arm = { restart, get state() { return state; }, get pos() { return pos; }, get tip() { return joints(); } };
  }
  document.querySelectorAll('[data-arm]').forEach(init);
})();
