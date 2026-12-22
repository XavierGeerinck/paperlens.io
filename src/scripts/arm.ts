/**
 * The Fermata opener: a two-link arm that holds out its gripper.
 *
 *   clock — it leaves when the dial on its shoulder fills, whether or not you came
 *   watch — the dial becomes an eye, and it holds until the block arrives
 *
 * Markup: a `[data-arm]` section with an empty `.scene` svg. `[data-p]` and
 * `[data-acts]` give it something to say and buttons to say it with; `[data-h]`
 * lets it change the headline too. Without `[data-p]` (the 404 page) it just
 * keeps waiting and leaving.
 *
 * It is a toy. The percentages in COPY are the paper's.
 */

type Mode = 'clock' | 'watch';
type State = 'reach' | 'wait' | 'grab' | 'snap' | 'carry' | 'away' | 'done';
type Act = 'hand' | 'again' | 'watch' | 'clock';
interface Point { x: number; y: number }

const NS = 'http://www.w3.org/2000/svg';
const clamp = (v: number, a: number, b: number) => Math.max(a, Math.min(b, v));

function el<K extends keyof SVGElementTagNameMap>(name: K, parent: Element, attrs: Record<string, string | number> = {}) {
  const node = document.createElementNS(NS, name);
  set(node, attrs);
  parent.append(node);
  return node;
}
function set(node: Element, attrs: Record<string, string | number>) {
  for (const key in attrs) node.setAttribute(key, String(attrs[key]));
}

const COPY: Record<string, [string, string, Act[]]> = {
  wait: ['Hand the robot the block. Take your time.', 'Drag the white block into the gripper whenever you’re ready.', ['hand']],
  left: ['It left without you.', 'It had learned how long a handover usually takes, not how to tell when you’re ready. When a partner pauses, a leading robot policy goes from 46% success to 10%.', ['again', 'watch']],
  quick: ['You made it. Now try being late.', 'On time, this robot looks perfectly capable. The dial on its shoulder is the only thing it was checking.', ['again', 'watch']],
  watch: ['This one keeps an eye on you.', 'Same arm, same skill. It holds still until you’re ready, so leave it hanging as long as you like.', ['hand']],
  waited: ['It knew what to do. It didn’t know when.', 'Held still until its partner was ready, the same policy got its full 46% back. Nothing was wrong with its skills.', ['clock', 'watch']],
};
const PILL: Record<Act, string> = {
  hand: 'Hand it over',
  again: 'Try again',
  watch: 'Try one that watches you',
  clock: 'Back to the impatient one',
};

export function mountArm(root: HTMLElement) {
  const svg = root.querySelector<SVGSVGElement>('.scene');
  if (!svg || root.dataset.bound) return;
  root.dataset.bound = '1';

  const still = matchMedia('(prefers-reduced-motion: reduce)').matches;
  const h = root.querySelector<HTMLElement>('[data-h]');
  const p = root.querySelector<HTMLElement>('[data-p]');
  const acts = root.querySelector<HTMLElement>('[data-acts]');
  const paper = getComputedStyle(root).getPropertyValue('--c').trim() || '#FFC400';

  const g = el('g', svg);
  const base = el('path', g), l1 = el('path', g), l2 = el('path', g);
  const shoulder = el('circle', g), dialBg = el('circle', g, { fill: paper }), dial = el('path', g), pupil = el('circle', g);
  const elbow = el('circle', g), elbowPin = el('circle', g, { fill: paper });
  const block = el('rect', svg, { class: 'block-piece hop', fill: '#fff', rx: 5 });
  const hand = el('g', svg), palm = el('path', hand), f1 = el('path', hand), f2 = el('path', hand);
  const wrist = el('circle', svg), wristPin = el('circle', svg, { fill: paper });

  let W = 0, H = 0, u = 1, bx = 0, sy = 0, B = 0, L1 = 0, L2 = 0, G = 0;
  let home: Point = { x: 0, y: 0 };
  let q: number[] | null = null;
  let state: State = 'reach', mode: Mode = 'clock';
  let clock = 0, open = 1, first = true, vy = 0, auto = 0, timer = 0, attached = false, seen = true;
  let pos: Point = { x: 0, y: 0 };
  let drag: { dx: number; dy: number } | null = null;

  function size() {
    const r = root.getBoundingClientRect();
    W = r.width;
    H = r.height;
    if (!W || !H) return;
    const phone = W <= 860;
    u = phone ? clamp(W / 700, 0.5, 0.68) : Math.min(W / 1440, H / 860) * 1.12;
    bx = W * (phone ? 0.44 : 0.675);
    B = Math.max(84 * u, 50);
    sy = H - 74 * u;
    L1 = 285 * u;
    L2 = 255 * u;
    G = 92 * u;
    home = { x: Math.min(bx + 385 * u, W - B * 0.72), y: H - B / 2 };
    svg!.setAttribute('viewBox', `0 0 ${W} ${H}`);
    set(block, { width: B, height: B });
    if (!attached && !drag) pos = { ...home };
    const s = 78 * u;
    base.setAttribute('d', `M${bx - s * 1.5} ${H}L${bx - s} ${sy}H${bx + s}L${bx + s * 1.5} ${H}Z`);
    if (q) draw(q);
  }

  /** inverse kinematics; the elbow always points up */
  function solve(tx: number, ty: number, a: number): number[] {
    const wx = tx - G * Math.cos(a) - bx, wy = ty - G * Math.sin(a) - sy;
    const d = clamp(Math.hypot(wx, wy), Math.abs(L1 - L2) + 1, L1 + L2 - 1);
    const k = Math.acos(clamp((L1 * L1 + d * d - L2 * L2) / (2 * L1 * d), -1, 1));
    const e = Math.acos(clamp((L1 * L1 + L2 * L2 - d * d) / (2 * L1 * L2), -1, 1));
    const side = wx >= 0 ? 1 : -1;
    let q1 = Math.atan2(wy, wx) - side * k;
    if (q1 > Math.PI / 2) q1 -= 2 * Math.PI;
    return [q1, side * (Math.PI - e), a];
  }

  function goal(): number[] {
    if (state === 'reach' || state === 'wait' || state === 'grab' || state === 'snap') {
      const t = { x: Math.min(bx + 318 * u, W - B * 0.75), y: H - 318 * u };
      if (mode === 'watch' && state === 'wait') {
        t.x += clamp((pos.x - t.x) * 0.3, -46 * u, 30 * u);
        t.y += clamp((pos.y - t.y) * 0.3, -50 * u, 70 * u);
      }
      return solve(t.x, t.y, 0);
    }
    return solve(bx - 236 * u, H - B / 2 - 4 * u, Math.PI / 2 + 0.12);
  }

  function joints(q: number[]) {
    const ex = bx + L1 * Math.cos(q[0]), ey = sy + L1 * Math.sin(q[0]);
    const a = q[0] + q[1], wx = ex + L2 * Math.cos(a), wy = ey + L2 * Math.sin(a);
    return { ex, ey, wx, wy, tx: wx + G * Math.cos(q[2]), ty: wy + G * Math.sin(q[2]) };
  }

  const limb = (x1: number, y1: number, r1: number, x2: number, y2: number, r2: number) => {
    const d = Math.hypot(x2 - x1, y2 - y1) || 1, nx = -(y2 - y1) / d, ny = (x2 - x1) / d;
    return `M${x1 + nx * r1} ${y1 + ny * r1}L${x2 + nx * r2} ${y2 + ny * r2}A${r2} ${r2} 0 0 0 ${x2 - nx * r2} ${y2 - ny * r2}L${x1 - nx * r1} ${y1 - ny * r1}Z`;
  };
  const circle = (c: Element, cx: number, cy: number, r: number) => set(c, { cx, cy, r: Math.max(r, 0) });

  function draw(q: number[]) {
    const j = joints(q);
    l1.setAttribute('d', limb(bx, sy, 60 * u, j.ex, j.ey, 42 * u));
    l2.setAttribute('d', limb(j.ex, j.ey, 40 * u, j.wx, j.wy, 25 * u));
    circle(shoulder, bx, sy, 80 * u);
    circle(elbow, j.ex, j.ey, 54 * u);
    circle(elbowPin, j.ex, j.ey, 19 * u);
    circle(wrist, j.wx, j.wy, 31 * u);
    circle(wristPin, j.wx, j.wy, 10 * u);

    const r = 58 * u;
    circle(dialBg, bx, sy, mode === 'clock' && clock >= 1 ? 0 : r);
    if (mode === 'watch') {
      const a = Math.atan2(pos.y - sy, pos.x - bx);
      dial.setAttribute('d', '');
      circle(pupil, bx + Math.cos(a) * r * 0.42, sy + Math.sin(a) * r * 0.42, r * 0.48);
    } else {
      const c = Math.min(clock, 0.9999), t = c * 2 * Math.PI - Math.PI / 2;
      circle(pupil, bx, sy, 0);
      dial.setAttribute('d', c > 0 ? `M${bx} ${sy}V${sy - r}A${r} ${r} 0 ${c > 0.5 ? 1 : 0} 1 ${bx + r * Math.cos(t)} ${sy + r * Math.sin(t)}Z` : '');
    }

    // the gripper, drawn along +x from the wrist
    const T = 25 * u, shut = attached ? B / 2 + T * 0.5 : 13 * u, gap = shut + (B / 2 + 30 * u - shut) * open;
    const deg = (q[2] * 180) / Math.PI, back = G - B / 2 - 22 * u, F = G + B * 0.42;
    hand.setAttribute('transform', `translate(${j.wx} ${j.wy}) rotate(${deg})`);
    palm.setAttribute('d', `M0 ${-15 * u}H${back}V${-gap - T / 2}H${back + T}V${gap + T / 2}H${back}V${15 * u}H0Z`);
    f1.setAttribute('d', `M${back} ${-gap - T / 2}H${F}L${F + 12 * u} ${-gap + T * 0.9}H${F - 14 * u}L${F - 22 * u} ${-gap + T / 2}H${back}Z`);
    f2.setAttribute('d', `M${back} ${gap + T / 2}H${F}L${F + 12 * u} ${gap - T * 0.9}H${F - 14 * u}L${F - 22 * u} ${gap - T / 2}H${back}Z`);
    set(block, { x: pos.x - B / 2, y: pos.y - B / 2, transform: `rotate(${attached ? deg : 0} ${pos.x} ${pos.y})` });
  }

  function say(key: keyof typeof COPY) {
    root.dataset.state = key;
    if (!p || !acts) return;
    const [headline, text, buttons] = COPY[key];
    p.textContent = text;
    // one sentence per line, so the headline never breaks mid-thought
    h?.replaceChildren(
      ...headline.split(/(?<=\.) /).flatMap((sentence) => {
        const span = document.createElement('span');
        span.textContent = sentence;
        return [span, ' '];
      })
    );
    // the pressed button is about to disappear; keep keyboard focus where it was
    const focused = acts.contains(document.activeElement);
    acts.replaceChildren(
      ...buttons.map((id, i) => {
        const button = document.createElement('button');
        button.type = 'button';
        button.className = `pill${i ? ' alt' : ''}`;
        button.textContent = id === 'watch' && key === 'waited' ? 'Try again' : PILL[id];
        button.addEventListener('click', () => {
          if (id === 'hand') {
            auto = 0.0001;
            drag = null;
          } else restart(id === 'watch' ? 'watch' : 'clock');
        });
        return button;
      })
    );
    if (focused) acts.querySelector('button')?.focus({ preventScroll: true });
  }

  function restart(next: Mode) {
    mode = next;
    clock = vy = auto = timer = 0;
    open = 1;
    attached = first = false;
    pos = { ...home };
    state = 'reach';
    say(next === 'watch' ? 'watch' : 'wait');
  }

  const at = (e: PointerEvent): Point => {
    const r = svg.getBoundingClientRect();
    return { x: ((e.clientX - r.left) * W) / r.width, y: ((e.clientY - r.top) * H) / r.height };
  };
  block.addEventListener('pointerdown', (e) => {
    if (attached) return;
    e.preventDefault();
    block.setPointerCapture(e.pointerId);
    block.classList.remove('hop');
    const m = at(e);
    drag = { dx: pos.x - m.x, dy: pos.y - m.y };
    auto = vy = 0;
  });
  block.addEventListener('pointermove', (e) => {
    if (!drag) return;
    const m = at(e);
    pos.x = clamp(m.x + drag.dx, B / 2, W - B / 2);
    pos.y = clamp(m.y + drag.dy, B / 2, H - B / 2);
  });
  const drop = () => {
    drag = null;
    vy = 0;
  };
  block.addEventListener('pointerup', drop);
  block.addEventListener('pointercancel', drop);

  function step(dt: number) {
    const want = goal();
    q ??= still ? want : solve(bx + 250 * u, H - 120 * u, 0.9);
    let err = 0;
    const speed = state === 'away' || state === 'carry' ? 3.1 : 3.8;
    for (let i = 0; i < 3; i++) {
      const d = want[i] - q[i];
      err = Math.max(err, Math.abs(d));
      q[i] += still ? d : clamp(d * (1 - Math.exp(-7 * dt)), -speed * dt, speed * dt);
    }
    const j = joints(q);

    if (auto && !attached) {
      auto = Math.min(1, auto + dt / 0.7);
      const k = auto * auto * (3 - 2 * auto);
      pos.x += (j.tx - pos.x) * k;
      pos.y += (j.ty - pos.y) * k;
      if (auto === 1 && state !== 'wait' && state !== 'reach') auto = 0;
    }

    if (state === 'reach' && err < 0.06) state = 'wait';
    if (state === 'wait') {
      if (Math.hypot(pos.x - j.tx, pos.y - j.ty) < 58 * u) {
        state = 'grab';
        attached = true;
        drag = null;
        auto = timer = 0;
      } else if (mode === 'clock' && (clock += dt / (first ? 5.4 : 4.2)) >= 1) {
        state = 'snap';
        timer = auto = 0;
      }
    }
    if (state === 'grab' || state === 'snap') {
      open = Math.max(0, open - dt / 0.22);
      timer += dt;
      if (timer > 0.5) {
        state = state === 'grab' ? 'carry' : 'away';
        err = 9; // it has only just been told where to go
        if (state === 'away') say('left');
      }
    }
    if ((state === 'carry' || state === 'away') && err < 0.05) {
      timer = 0;
      if (state === 'carry') {
        attached = false;
        pos.y = H - B / 2;
        say(mode === 'watch' ? 'waited' : 'quick');
      }
      state = 'done';
    }
    if (state === 'done') {
      open = Math.min(1, open + dt / 0.3);
      timer += dt;
      if (!p && timer > 2.6) restart('clock');
    }

    if (attached) pos = { x: j.tx, y: j.ty };
    else if (!drag && !auto && pos.y < H - B / 2) {
      vy += 3200 * u * dt;
      pos.y = Math.min(H - B / 2, pos.y + vy * dt);
    }
    draw(q);
  }

  const inView = new IntersectionObserver((e) => (seen = e[e.length - 1].isIntersecting), { threshold: 0.35 });
  const resized = new ResizeObserver(size);
  inView.observe(root);
  resized.observe(root);

  let last = 0;
  const loop = (t: number) => {
    // a view transition swaps the page out from under us
    if (!root.isConnected) {
      inView.disconnect();
      resized.disconnect();
      return;
    }
    const dt = Math.min((t - last) / 1000, 0.05);
    last = t;
    if (seen && W && !document.hidden) step(dt);
    requestAnimationFrame(loop);
  };

  size();
  say('wait');
  document.fonts.ready.then(() => requestAnimationFrame((t) => loop((last = t))));

  // lets a test follow the arm without reading pixels
  Object.assign(root, {
    arm: {
      get state() { return state; },
      get block() { return { ...pos }; },
      get tip() { return q ? joints(q) : null; },
    },
  });
}
