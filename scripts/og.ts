#!/usr/bin/env bun
/**
 * Social cards, drawn at build time.
 *
 * Every entry gets a 1200x630 PNG in its own paper colour, with its claim set as
 * large as it will go: a card is seen at thumb size in a feed, so it says one
 * thing. The site's own card is the robot from the home page.
 *
 *   bun scripts/og.ts           # only what is missing or stale
 *   bun scripts/og.ts --force   # redraw everything
 */

import { existsSync, mkdirSync, readFileSync, statSync } from "node:fs";
import { chromium, type Browser } from "playwright";
import { TOPICS, claimOf, minutes, nameOf, plain, topicOf } from "../src/lib/topics";
import { readEntries, type Entry } from "./lib/entries";

const OUT_DIR = "public/og";
const FONTS = {
	"SG Condensed": "public/fonts/special-gothic-condensed.woff2",
	"Special Gothic": "public/fonts/special-gothic.woff2",
};
const force = Bun.argv.includes("--force");
/** a change to the design makes every card stale, not just the edited entries */
const DESIGN = Math.max(...["scripts/og.ts", "src/lib/topics.ts"].map((f) => statSync(f).mtimeMs));

const escape = (s: string) =>
	s
		.replace(/&/g, "&amp;")
		.replace(/</g, "&lt;")
		.replace(/>/g, "&gt;")
		.replace(/"/g, "&quot;");

function shell(color: string, body: string): string {
	const faces = Object.entries(FONTS)
		.map(
			([name, file]) =>
				`@font-face { font-family: '${name}'; font-weight: 400 700; src: url(data:font/woff2;base64,${readFileSync(file).toString("base64")}) format('woff2'); }`,
		)
		.join("\n");
	return `<!doctype html>
<html><head><meta charset="utf-8"><style>
${faces}
* { margin: 0; padding: 0; box-sizing: border-box; }
body {
  width: 1200px; height: 630px; overflow: hidden; position: relative;
  background: ${color}; color: #000; padding: 44px 56px 46px;
  font: 600 30px/1.3 'Special Gothic', sans-serif; -webkit-font-smoothing: antialiased;
  display: flex; flex-direction: column; justify-content: space-between; gap: 24px;
}
h1 { font: 400 150px/0.9 'SG Condensed', sans-serif; letter-spacing: -0.012em; text-wrap: balance; flex: 1; min-height: 0; }
.foot { display: flex; justify-content: space-between; align-items: baseline; gap: 40px; }
.foot span:first-child { white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.foot span:last-child { white-space: nowrap; }
.mark { font: 400 44px/1 'SG Condensed', sans-serif; }
svg { position: absolute; right: 40px; bottom: 0; width: 640px; }
</style></head><body>${body}
<script>
// the largest size at which the claim still fits the space above the footer
const h = document.querySelector('h1');
window.fit = document.fonts.ready.then(() => {
  const room = h.clientHeight;
  h.style.flex = 'none';
  let size = 150;
  while ((h.scrollHeight > room || h.scrollWidth > h.clientWidth) && size > 48) h.style.fontSize = (size -= 2) + 'px';
});
</script></body></html>`;
}

function entryCard(entry: Entry): string {
	return shell(
		TOPICS[topicOf(entry)].color,
		`<h1>${escape(plain(claimOf(entry)))}</h1>
<div class="foot"><span>${escape(nameOf(entry.title))}, ${minutes(entry.readTime)} minute read</span><span class="mark">PaperLens</span></div>`,
	);
}

function defaultCard(): string {
	return shell(
		TOPICS.robots.color,
		`<svg viewBox="0 0 640 520" aria-hidden="true">
  <path d="M60 520L98 446H212L250 520ZM112 446L118 170L212 170L214 446ZM166 128L430 196L424 256L160 216Z"/>
  <circle cx="155" cy="446" r="78"/><circle cx="165" cy="172" r="54"/><circle cx="428" cy="226" r="33"/>
  <circle cx="155" cy="446" r="56" fill="${TOPICS.robots.color}"/><circle cx="165" cy="172" r="19" fill="${TOPICS.robots.color}"/><circle cx="428" cy="226" r="11" fill="${TOPICS.robots.color}"/>
  <path d="M155 446V390A56 56 0 0 1 209 461Z"/>
  <path d="M428 211H478V138H566L578 162H552L544 162H502V290H544H552H578L566 314H478V241H428Z"/>
  <rect x="544" y="436" width="84" height="84" rx="5" fill="#fff"/>
</svg>
<h1 style="max-width:590px">New AI papers, turned into things you can try.</h1>
<div class="foot"><span class="mark">PaperLens</span></div>`,
	);
}

async function draw(browser: Browser, html: string, out: string) {
	const page = await browser.newPage({ viewport: { width: 1200, height: 630 } });
	await page.setContent(html, { waitUntil: "load" });
	await page.evaluate(() => (window as unknown as { fit: Promise<void> }).fit);
	await page.screenshot({ path: out, type: "png" });
	await page.close();
}

/** a card is stale when its entry has been edited since it was drawn */
function stale(out: string, source: string): boolean {
	if (force || !existsSync(out)) return true;
	return Math.max(statSync(source).mtimeMs, DESIGN) > statSync(out).mtimeMs;
}

async function main() {
	for (const file of Object.values(FONTS)) {
		if (!existsSync(file)) throw new Error(`missing ${file} — the card needs the site typeface`);
	}
	mkdirSync(OUT_DIR, { recursive: true });

	const entries = readEntries();
	const todo = entries.filter((e) => stale(`${OUT_DIR}/${e.slug}.png`, e.file));
	const defaultOut = "public/og-default.png";
	const needsDefault = stale(defaultOut, "scripts/og.ts");

	if (!todo.length && !needsDefault) {
		console.error(`# og: ${entries.length} cards up to date`);
		return;
	}

	const browser = await chromium.launch();
	try {
		if (needsDefault) {
			await draw(browser, defaultCard(), defaultOut);
			console.error("  og-default.png");
		}
		// four at a time: a redesign redraws every card, and one by one that is most of the build
		const queue = [...todo];
		await Promise.all(
			Array.from({ length: 4 }, async () => {
				for (let entry = queue.shift(); entry; entry = queue.shift()) {
					await draw(browser, entryCard(entry), `${OUT_DIR}/${entry.slug}.png`);
					console.error(`  og/${entry.slug}.png`);
				}
			}),
		);
	} finally {
		await browser.close();
	}
	console.error(`# og: drew ${todo.length + (needsDefault ? 1 : 0)} card(s)`);
}

await main();
