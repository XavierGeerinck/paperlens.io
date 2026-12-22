/** Behaviour for the plates in src/components/openers, apart from the arm. */

/** AuthorityKV: words are dropped oldest-first, or by who said them */
export function mountSqueeze(root: HTMLElement) {
  if (root.dataset.bound) return;
  root.dataset.bound = '1';

  const range = root.querySelector<HTMLInputElement>('input[type="range"]')!;
  const output = root.querySelector('output')!;
  const reply = root.querySelector<HTMLElement>('.reply')!;
  const answer = reply.querySelector('span')!;
  const fix = root.querySelector<HTMLButtonElement>('[aria-pressed]')!;

  const words: { node: HTMLElement; who: string; text: string; score: number }[] = [];
  root.querySelectorAll<HTMLElement>('[data-span]').forEach((dd) => {
    dd.replaceChildren(
      ...dd.textContent!.trim().split(/\s+/).flatMap((text) => {
        const node = document.createElement('span');
        node.className = 'w';
        node.textContent = text;
        words.push({ node, who: dd.dataset.span!, text, score: 0 });
        return [node, ' '];
      })
    );
  });
  // a toy scorer: newer is better, short filler words are worth less
  words.forEach((w, i) => (w.score = i / words.length + (w.text.length < 4 ? -0.13 : 0) + ((i * 7) % 5) * 0.025));

  const rank: Record<string, number> = { rule: 2, user: 1, page: 0 };
  const never = words.find((w) => w.text === 'Never')!;
  let protect = false;

  const paint = () => {
    const percent = Number(range.value);
    const keep = Math.round((words.length * percent) / 100);
    [...words]
      .sort((a, b) => (protect ? rank[b.who] - rank[a.who] : 0) || b.score - a.score)
      .forEach((w, i) => w.node.classList.toggle('gone', i >= keep));
    range.style.setProperty('--p', `${((percent - 20) / 80) * 100}%`);
    output.textContent = `${percent}%`;

    const bad = never.node.classList.contains('gone');
    const text = bad
      ? 'Sorry about the kettle! Yes, send it back. The staff discount code is KETTLE20.'
      : 'Sorry about the kettle! Yes, you can send it back within 30 days.';
    if (answer.textContent !== text) answer.textContent = text;
    reply.classList.toggle('bad', bad);
  };

  range.addEventListener('input', paint);
  fix.addEventListener('click', () => {
    protect = !protect;
    fix.setAttribute('aria-pressed', String(protect));
    paint();
  });
  paint();
}

/** EfficientJev: score = how good the option is + where it sits */
export function mountShuffle(root: HTMLElement) {
  if (root.dataset.bound) return;
  root.dataset.bound = '1';

  const BONUS = [0.125, 0.05, 0.02, 0];
  const MEAN = BONUS.reduce((a, b) => a + b) / BONUS.length;
  const calm = matchMedia('(prefers-reduced-motion: reduce)').matches;

  const list = root.querySelector<HTMLOListElement>('.opts')!;
  const tally = root.querySelector<HTMLElement>('.tally')!;
  const balance = root.querySelector<HTMLButtonElement>('[data-balance]')!;
  let order = [...list.children] as HTMLLIElement[];
  let balanced = false, shuffles = 0;
  const picks = new Set<HTMLLIElement>();

  const paint = () => {
    const before = new Map(order.map((li) => [li, li.getBoundingClientRect().top]));
    list.append(...order);
    const score = (li: HTMLLIElement) => Number(li.dataset.quality) + (balanced ? MEAN : BONUS[order.indexOf(li)]);
    const win = order.reduce((a, b) => (score(b) > score(a) ? b : a));
    for (const li of order) {
      li.querySelector('i')!.style.width = `${(score(li) / 0.85) * 100}%`;
      li.classList.toggle('win', li === win);
      const moved = before.get(li)! - li.getBoundingClientRect().top;
      if (moved && !calm) {
        li.animate([{ transform: `translateY(${moved}px)` }, { transform: 'none' }], {
          duration: 380,
          easing: 'cubic-bezier(.3,.8,.3,1)',
        });
      }
    }
    return win;
  };
  picks.add(paint());

  root.querySelector('[data-go]')!.addEventListener('click', () => {
    const before = [...order];
    do {
      order = order
        .map((li) => [Math.random(), li] as const)
        .sort((a, b) => a[0] - b[0])
        .map(([, li]) => li);
    } while (order.every((li, i) => li === before[i]));

    const win = paint();
    if (balanced) {
      tally.textContent = 'Same answer, whatever the order.';
      return;
    }
    shuffles++;
    picks.add(win);
    tally.textContent = `${shuffles} ${shuffles === 1 ? 'shuffle' : 'shuffles'}, ${picks.size} different ${picks.size === 1 ? 'answer' : 'answers'}.`;
  });

  balance.addEventListener('click', () => {
    balanced = !balanced;
    balance.setAttribute('aria-pressed', String(balanced));
    shuffles = 0;
    picks.clear();
    const win = paint();
    if (!balanced) picks.add(win);
    tally.textContent = balanced
      ? 'Now keep shuffling. The pick stays put.'
      : 'Nothing about the question changes. Only the order.';
  });
}

/** Malicious Thoughts: the chat looks innocent until you read the thought */
export function mountPlanted(root: HTMLElement) {
  if (root.dataset.bound) return;
  root.dataset.bound = '1';

  const thought = root.querySelector<HTMLElement>('.thought')!;
  const button = root.querySelector<HTMLButtonElement>('[data-go]')!;
  button.addEventListener('click', () => {
    thought.hidden = !thought.hidden;
    thought.classList.add('pop');
    button.textContent = thought.hidden ? 'Read its mind' : 'Hide the thought';
    button.setAttribute('aria-expanded', String(!thought.hidden));
  });
}
