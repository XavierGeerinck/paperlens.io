/** Topic buttons and search over the claims already in the page (ClaimList.astro). */
import { claimSize } from '../lib/claim-size';

export function mountFind(root: HTMLElement) {
  if (root.dataset.bound) return;
  root.dataset.bound = '1';

  const box = root.querySelector<HTMLInputElement>('input[type="search"]')!;
  const buttons = [...root.querySelectorAll<HTMLButtonElement>('.topic')];
  const list = root.parentElement!.querySelector('.claims')!;
  const none = root.parentElement!.querySelector<HTMLElement>('.none')!;
  const rows = [...list.children] as HTMLLIElement[];
  let topic: string | null = null;

  const paint = () => {
    const words = box.value.trim().toLowerCase().split(/\s+/).filter(Boolean);
    let shown = 0;
    for (const row of rows) {
      const hit = (!topic || row.dataset.topic === topic) && words.every((w) => row.dataset.find!.includes(w));
      row.hidden = !hit;
      if (hit) row.querySelector('a')!.style.setProperty('--s', claimSize(shown++));
    }
    none.textContent = shown ? '' : `No paper mentions “${box.value.trim()}” yet. Try a topic above, or a shorter word.`;
  };

  for (const button of buttons) {
    button.addEventListener('click', () => {
      topic = topic === button.dataset.topic ? null : button.dataset.topic!;
      buttons.forEach((b) => b.setAttribute('aria-pressed', String(b.dataset.topic === topic)));
      root.classList.toggle('on', topic !== null);
      paint();
    });
  }
  box.addEventListener('input', paint);
  // the browser restores the box on back and forward, but not the list
  if (box.value) paint();
}
