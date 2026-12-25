/**
 * The Platonic Representation entry makes claims about what its toy world does.
 * These tests hold the model, and the numbers quoted in the article, to them.
 */
import { describe, expect, test } from "bun:test";
import { AVERAGE } from "../src/components/react/figures/SameSceneFigure";
import { FACES, LINKS, NAMED, SCENES, STYLES, bestTurn, det, dotOf, learn, meet, mismatch, pairLoss, sceneOf, sceneShare, scatter, shared, turn } from "../src/components/react/simulations/PlatonicWorld";

const article = await Bun.file(new URL("../src/content/ideas/platonic-representation-hypothesis-jepa.mdx", import.meta.url)).text();
const STARTS = 200;
const ROUNDS = 40;
const mean = (values: number[]) => values.reduce((a, b) => a + b, 0) / values.length;
const runs = (pairs: "good" | "bad") => Array.from({ length: STARTS }, (_, i) => meet(i + 1, pairs, ROUNDS));
const good = runs("good");
const bad = runs("bad");
const last = (m: (typeof good)[number]) => [m.photos[ROUNDS], m.texts[ROUNDS]] as const;

test("the world is a dodecahedron", () => {
	expect(SCENES).toBe(20);
	expect(LINKS).toHaveLength(30);
	expect(FACES).toHaveLength(12);
});

describe("good views", () => {
	test("two AIs agree up to one turn, from every start", () => {
		for (const m of good) {
			const [photos, texts] = last(m);
			expect(mismatch(photos, texts, m.fit)).toBeLessThan(0.0005);
			expect(det(m.fit)).toBeCloseTo(1, 6);
			expect(sceneShare(texts)).toBeGreaterThan(0.999);
			expect(shared(photos, texts)).toBe(1);
		}
	});

	test("both rebuild the solid: all 30 edges equally long", () => {
		const map = learn(5, "good", 80)[80];
		const long = LINKS.map(([a, b]) => Math.hypot(...map[dotOf(a, 0)].map((v, i) => v - map[dotOf(b, 0)][i])));
		expect(Math.max(...long) - Math.min(...long)).toBeLessThan(1e-6);
	});

	test("the three named scenes settle the turn for the other 17", () => {
		const three = NAMED.map((n) => n.scene);
		for (const m of good) {
			const [photos, texts] = last(m);
			expect(mismatch(photos, texts, bestTurn(photos, texts, true, three))).toBeLessThan(0.0005);
		}
	});
});

describe("bad views", () => {
	test("no turn gets past two thirds, which is the paper's lower limit", () => {
		for (const m of bad) {
			const [photos, texts] = last(m);
			const left = mismatch(photos, texts, bestTurn(photos, texts, true));
			// Theorem 3, with both sides divided by 2k
			expect(left).toBeGreaterThanOrEqual(1 - sceneShare(texts) - 1e-6);
		}
		expect(Math.round(mean(bad.map((m) => 1 - mismatch(...last(m), m.fit))) * 100)).toBe(67);
		expect(Math.round(mean(bad.map((m) => sceneShare(m.texts[ROUNDS]))) * 100)).toBe(67);
		expect(Math.round(mean(bad.map((m) => shared(...last(m)))) * 100)).toBe(50);
		expect(article).toContain("| Fit with the photo map, at the best turn | **100%** | 67% |");
		expect(article).toContain("| Closest scenes that both maps agree on | **100%** | 50% |");
	});

	test("a shadow still tells the scenes apart: nearly every photo finds its caption", () => {
		const found = bad.map((m) => {
			const [photos, texts] = last(m);
			const turned = texts.map((p) => turn(m.fit, p));
			return Array.from({ length: SCENES }, (_, s) => {
				const far = turned.map((p) => Math.hypot(...p.map((v, i) => v - photos[dotOf(s, 1)][i])));
				return sceneOf(far.indexOf(Math.min(...far))) === s ? 1 : 0;
			}).reduce((a: number, b) => a + b, 0);
		});
		expect(mean(found)).toBeGreaterThan(19);
	});
});

describe("pairs that only ever show one scene", () => {
	test("the score is perfect and the scenes stay where they started", () => {
		const map = learn(3, "good", 400, 0);
		expect(pairLoss(map[400], "good", 0)).toBeLessThan(1e-9);
		const [early, late] = [map[1], map[400]];
		expect(mismatch(early, late)).toBeLessThan(1e-9);
	});

	test("the averages in the figure are what the model gives", () => {
		for (const row of AVERAGE) {
			const fits = Array.from({ length: 100 }, (_, i) => {
				const [a, b] = [2 * (i + 1) + 1, 2 * (i + 1) + 2].map((seed) => learn(seed, "good", 400, row.linked));
				return [40, 400].map((r) => 1 - mismatch(a[r], b[r], bestTurn(a[r], b[r], true)));
			});
			expect(mean(fits.map((f) => f[0]))).toBeCloseTo(row.after40, 2);
			expect(mean(fits.map((f) => f[1]))).toBeCloseTo(row.after400, 2);
		}
		expect(article).toContain("with 2% of such pairs, 400 rounds bring the fit to 93%");
	}, 60_000);
});

test("an untrained map agrees with another by chance only", () => {
	const by = Array.from({ length: 200 }, (_, i) => shared(scatter(i + 1), scatter(i + 900)));
	expect(mean(by)).toBeCloseTo(3 / (SCENES - 1), 1);
	expect(scatter(1)).toHaveLength(SCENES * STYLES);
});
