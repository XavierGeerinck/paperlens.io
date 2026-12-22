/**
 * Everything the pages do that is not a React island. Runs again after each
 * view transition, so every mount function guards against running twice.
 */
import { mountArm } from './arm';
import { mountFind } from './find';
import { mountPlanted, mountShuffle, mountSqueeze } from './openers';

const each = (selector: string, mount: (el: HTMLElement) => void) =>
  document.querySelectorAll<HTMLElement>(selector).forEach(mount);

/** a wrapper lets wide code and tables scroll on their own, and holds the copy button */
function wrap(el: HTMLElement, className: string) {
  if (el.parentElement?.classList.contains(className)) return null;
  const box = document.createElement('div');
  box.className = className;
  el.replaceWith(box);
  box.append(el);
  return box;
}

function mountCode(pre: HTMLElement) {
  const box = wrap(pre, 'codeblock');
  if (!box) return;
  const copy = document.createElement('button');
  copy.type = 'button';
  copy.className = 'codeblock-copy';
  copy.textContent = 'Copy';
  copy.addEventListener('click', async () => {
    try {
      await navigator.clipboard.writeText(pre.innerText);
      copy.textContent = 'Copied';
    } catch {
      copy.textContent = 'Couldn’t copy';
    }
    setTimeout(() => (copy.textContent = 'Copy'), 1600);
  });
  box.append(copy);
}

function mountToc(toc: HTMLElement) {
  if (toc.dataset.bound) return;
  toc.dataset.bound = '1';
  const links = [...toc.querySelectorAll<HTMLAnchorElement>('a')];
  const seen = new IntersectionObserver(
    (entries) => {
      const hit = entries.find((e) => e.isIntersecting);
      if (!hit) return;
      for (const link of links) {
        if (link.getAttribute('href') === `#${hit.target.id}`) link.setAttribute('aria-current', 'location');
        else link.removeAttribute('aria-current');
      }
    },
    { rootMargin: '-10% 0px -75% 0px' }
  );
  for (const link of links) {
    // ids can start with a digit ("#1-the-thinking-highway"), which querySelector rejects
    const target = document.getElementById(link.getAttribute('href')!.slice(1));
    if (target) seen.observe(target);
  }
}

/** mermaid is ~450KB; most pages have no diagram, so it is fetched only for the ones that do */
function mountDiagrams() {
  if (document.querySelector('.mermaid-diagram:not(.mermaid-rendered)')) {
    import('../lib/mermaid-init').then((m) => m.renderDiagrams());
  }
}

document.addEventListener('astro:page-load', () => {
  each('[data-arm]', mountArm);
  each('[data-squeeze]', mountSqueeze);
  each('[data-shuffle]', mountShuffle);
  each('[data-planted]', mountPlanted);
  each('.find', mountFind);
  each('.doc pre', mountCode);
  each('.doc table', (table) => wrap(table, 'tablebox'));
  each('.toc', mountToc);
  mountDiagrams();
});

/** "/" goes to the search box, from anywhere */
document.addEventListener('keydown', (e) => {
  if (e.key !== '/' || e.metaKey || e.ctrlKey || e.altKey) return;
  if ((e.target as HTMLElement | null)?.closest?.('input, textarea, select, [contenteditable="true"]')) return;
  e.preventDefault();
  const box = document.querySelector<HTMLInputElement>('.find input');
  if (box) box.focus();
  else window.location.href = '/#papers';
});
