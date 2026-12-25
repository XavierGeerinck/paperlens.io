/**
 * The AlphaGo and AlphaStar entry makes claims about what its two models do.
 * These tests hold the models, and the numbers quoted in the article, to them.
 */
import { describe, expect, test } from "bun:test";
import { FULL_CIRCLE, type Method, VERSIONS, play } from "../src/components/react/simulations/SelfPlay";
import { DEFAULTS, EMPTY, after, choose, holes, moves, newborn, result, selfPlay } from "../src/components/react/simulations/TinyZero";

const article = await Bun.file(new URL("../src/content/ideas/alphago-alphastar-self-play.mdx", import.meta.url)).text();
const STARTS = 100;

/** averages over many random starts, for one training method */
function outcome(method: Method, pct: number, exploiters = true) {
	const sum = { skill: 0, past: 0, counter: 0, lost: 0 };
	for (let seed = 1; seed <= STARTS; seed++) {
		const run = play(method, (pct / 100) * FULL_CIRCLE, seed, exploiters);
		sum.skill += run.versions.at(-1)!.skill / STARTS;
		sum.past += run.worst.at(-1)!.rate / STARTS;
		sum.counter += run.counter.at(-1)! / STARTS;
		sum.lost += run.worst.at(-1)!.rate < 0.495 ? 1 : 0;
	}
	return sum;
}

describe("three ways to choose opponents", () => {
	test("with no rock-paper-scissors, playing only itself is fastest", () => {
		const self = outcome("self", 0).skill;
		expect(self).toBeGreaterThan(outcome("league", 0).skill + 2);
		expect(self).toBeGreaterThan(outcome("past", 0).skill * 2);
	});

	test("halfway, self-play looks perfect from the inside and is wide open to a counter", () => {
		const self = outcome("self", 50);
		const league = outcome("league", 50);
		expect(Math.abs(self.skill - league.skill)).toBeLessThan(1);
		expect(self.past).toBeGreaterThan(league.past);
		expect(self.counter).toBeLessThan(0.15);
	});

	test("at the opening setting, self-play loses to its own past from every start", () => {
		expect(outcome("self", 90).lost).toBe(STARTS);
		expect(outcome("league", 90).lost).toBe(0);
	});

	test("without exploiters the league is easy to counter too", () => {
		expect(outcome("league", 100, false).counter).toBeLessThan(0.1);
		expect(outcome("league", 100).counter).toBeGreaterThan(0.35);
	});

	test("runs repeat, and nobody leaves the disc", () => {
		for (const method of ["self", "past", "league"] as const) {
			const run = play(method, 3, 5);
			expect(run).toEqual(play(method, 3, 5));
			expect(run.versions).toHaveLength(VERSIONS);
			for (const v of [...run.versions, ...run.exploiters]) expect(Math.hypot(v.x, v.y)).toBeLessThan(1 + 1e-9);
		}
	});

	test("the article's table is what the model gives", () => {
		const rows = article.split("\n").filter((l) => /^\| (\*\*Only itself|\*\*League|Wins against)/.test(l));
		const quoted = rows.map((l) => l.split("|").slice(2, 5).map((c) => Number(c.replace(/[*%\s]/g, ""))));
		const shown = (["self", "league"] as const).flatMap((m) => {
			const at = [0, 50, 100].map((pct) => outcome(m, pct));
			return [at.map((o) => Math.round(o.skill)), at.map((o) => Math.round(o.past * 100)), at.map((o) => Math.round(o.counter * 100))];
		});
		expect(quoted).toEqual(shown);
	});
});

describe("the tiny AlphaGo Zero", () => {
	test("untrained, it can be beaten in the number of ways the article gives", () => {
		const fresh = newborn(1);
		expect(holes(fresh, 0).ways).toBe(487);
		expect(holes(fresh, DEFAULTS.looks).ways).toBe(54);
		expect(article).toContain("There are 487 ways to beat the untrained guess. Looking ahead cuts that to 54");
	});

	test("the way to beat it that it shows is a real one", () => {
		const fresh = newborn(1);
		const { brainStarts, moves: line } = holes(fresh, DEFAULTS.looks).example!;
		let board = EMPTY;
		let brainsTurn = brainStarts;
		for (const move of line) {
			expect(result(board)).toBeNull();
			expect(moves(board)).toContain(move);
			if (brainsTurn) expect(choose(fresh, board, DEFAULTS.looks)).toBe(move);
			board = after(board, move);
			brainsTurn = !brainsTurn;
		}
		expect(result(board)).toBe(-1);
		expect(brainsTurn).toBe(true);
	});

	// ten runs of a thousand games each, so these two take a few seconds
	const closed = (noise: number) =>
		Array.from({ length: 10 }, (_, i) => {
			const brain = newborn(i + 1);
			while (brain.games < 1000) selfPlay(brain, { ...DEFAULTS, noise });
			return holes(brain, DEFAULTS.looks).ways;
		}).filter((ways) => ways === 0).length;

	test("trying odd moves closes the holes", () => {
		expect(closed(DEFAULTS.noise)).toBe(8);
		expect(article).toContain("8 runs with odd moves ended with no way left");
	}, 30_000);

	test("playing only its favourites leaves them open", () => {
		expect(closed(0)).toBe(1);
		expect(article).toContain("Without odd moves, only 1 did");
	}, 30_000);
});
