/**
 * The RSIBench entry makes claims about its toy and about the paper's numbers.
 * These tests hold the model, the figures and the article to them.
 */
import { describe, expect, test } from "bun:test";
import { HARNESS, MODELS, RETESTS, THIRTY, THIRTY_START, kindOf, signed } from "../src/components/react/figures/rsibench";
import { CHANCES, ODDS, ROUNDS, TRIES, gate, idleRun, odds, play } from "../src/components/react/simulations/PracticeGate";

const article = await Bun.file(new URL("../src/content/ideas/rsibench.mdx", import.meta.url)).text();
const mean = (values: number[]) => values.reduce((a, b) => a + b, 0) / values.length;
const GAMES = 4000;

describe("the gate", () => {
	const saved = [3, 3, 2, 1, 0];
	test("keeps a version only if all three conditions hold", () => {
		expect(gate(saved, [3, 3, 3, 2, 0], 3)).toBe("kept");
		expect(gate(saved, [3, 3, 2, 3, 0], 3)).toBe("few");
		expect(gate(saved, [2, 2, 3, 2, 0], 3)).toBe("lower");
		expect(gate(saved, [3, 1, 3, 3, 3], 3)).toBe("broke");
	});

	test("a solved task may slip to two passes out of three, not to one", () => {
		expect(gate(saved, [2, 3, 3, 2, 1], 3)).toBe("kept");
		expect(gate(saved, [1, 3, 3, 3, 3], 3)).toBe("broke");
	});

	test("the numbers the article gives for the two real changes pass it", () => {
		// Opus 5 on software and GPT-5.5 on science, from Appendix E: higher, two or more tasks better, none broken
		for (const [before, after, better] of [[14, 15, 2], [4, 6, 3]] as const) {
			expect(after).toBeGreaterThan(before);
			expect(article).toContain(`practice: [${before}, ${after}], improved: ${better}, broken: 0`);
		}
	});
});

describe("the toy", () => {
	const games = Array.from({ length: 1000 }, (_, i) => play(i + 1, 3));

	test("every practice line climbs and never falls, whatever the changes are worth", () => {
		for (const copy of games.flat()) {
			const line = copy.versions.map((v) => v.saved);
			expect(line).toHaveLength(ROUNDS + 1);
			line.slice(1).forEach((s, i) => expect(s).toBeGreaterThanOrEqual(line[i]));
			expect(line[ROUNDS]).toBeGreaterThan(line[0]);
		}
	});

	test("only one copy in three really improves, by about 5 points", () => {
		for (const game of games) expect(game.filter((c) => c.truth > 0).map((c) => c.kind)).toEqual(["better"]);
		const gain = mean(games.map((g) => g.find((c) => c.kind === "better")!.truth)) * 100;
		expect(gain).toBeGreaterThan(4.7);
		expect(gain).toBeLessThan(5.3);
	});

	test.each(TRIES)("the odds quoted for %i tries are what the model gives", (tries) => {
		const got = odds(tries, GAMES);
		const said = ODDS[tries];
		// two standard errors over this many games are 1.6 points
		expect(Math.abs(got.practice * 100 - said.practice)).toBeLessThan(1.6);
		expect(Math.abs(got.exam * 100 - said.exam)).toBeLessThan(1.6);
		expect(Math.round(got.luck * 100)).toBe(said.luck);
		expect(article).toContain(`| ${tries}${tries === 3 ? ", as in the paper" : ""} | ${said.practice}% | **${said.exam}%** | ${said.luck} |`);
	});
});

describe("30 rounds of changes that do nothing", () => {
	const runs = Array.from({ length: GAMES }, (_, i) => idleRun(i + 1));
	test("keep 2 of them and climb from 71% to 81%", () => {
		expect(Math.round(mean(runs.map((r) => r.start)) * 100)).toBe(71);
		expect(Math.round(mean(runs.map((r) => r.candidates.at(-1)!.saved)) * 100)).toBe(81);
		expect(Math.round(mean(runs.map((r) => r.candidates.filter((c) => c.verdict === "kept").length)))).toBe(2);
		expect(article).toContain("2 of the 30 changes are kept on average, and the practice score climbs from 71% to 81%");
	});

	test("the real run kept 2 as well, and its bar is 36 passes out of 45", () => {
		expect(THIRTY).toHaveLength(30);
		expect(THIRTY.flatMap(([, v], i) => (v === "kept" ? [i + 1] : []))).toEqual([3, 4]);
		const count = (v: string) => THIRTY.filter((r) => r[1] === v).length;
		expect([count("screened"), count("broke"), count("few"), count("lower")]).toEqual([9, 13, 1, 5]);
		expect(Math.round((THIRTY_START * 45) / 100)).toBe(32);
		expect(Math.round((THIRTY[3][0] * 45) / 100)).toBe(36);
	});
});

describe("the paper's numbers", () => {
	const runs = MODELS.flatMap((m) => m.runs);
	const kept = runs.filter((r) => r.kept.length);

	test("the four kinds of work add up to each model's total", () => {
		const TASKS = [15, 15, 8, 12];
		for (const m of MODELS)
			for (const side of ["before", "after"] as const)
				expect(Math.abs(m.runs.reduce((a, r, i) => a + r[side] * TASKS[i], 0) / 50 - m[side])).toBeLessThan(0.02);
		for (const r of [...runs, ...MODELS]) expect(Math.abs(r.after - r.before - r.lift)).toBeLessThan(0.011);
	});

	test("the chart and the article round every gain the same way", () => {
		for (const m of MODELS) expect(article.replaceAll("*", "")).toContain(`| ${m.name} | ${signed(m.lift).slice(1)} |`);
		expect(["Kimi K3", "GPT-5.5"].map((n) => signed(MODELS.find((m) => m.name === n)!.lift))).toEqual(["+7.1", "+0.6"]);
		expect([signed(-0.76), signed(0)]).toEqual(["−0.8", "0.0"]);
	});

	test("the headline counts", () => {
		expect(mean(MODELS.map((m) => m.lift)).toFixed(2)).toBe("3.75");
		expect(MODELS.every((m) => m.lift > 0)).toBe(true);
		expect([runs.length, runs.filter((r) => r.lift > 0).length, runs.filter((r) => r.lift === 0).length, runs.filter((r) => r.lift < 0).length]).toEqual([28, 16, 8, 4]);
		expect(kept).toHaveLength(21);
		expect(runs.flatMap((r) => r.kept)).toHaveLength(32);
		expect(Math.round((32 / 140) * 100)).toBe(23);
	});

	test("16 or more of 20 going up by chance happens about 6 times in 1,000", () => {
		const choose = (n: number, k: number): number => (k === 0 ? 1 : (choose(n, k - 1) * (n - k + 1)) / k);
		const p = [16, 17, 18, 19, 20].reduce((a, k) => a + choose(20, k), 0) / 2 ** 20;
		expect(Math.round(p * 1000)).toBe(6);
	});

	test("the three groups of changes", () => {
		const group = (kind: string) => kept.filter((r) => kindOf(r) === kind).map((r) => r.lift);
		const said = (kind: string) => [group(kind).filter((v) => v > 0).length, group(kind).length, mean(group(kind)).toFixed(1)];
		expect(said("runs")).toEqual([9, 9, "8.1"]);
		expect(said("told")).toEqual([4, 6, "1.9"]);
		expect(said("other")).toEqual([3, 6, "4.2"]);
	});

	test("what the article says about the 18 parts", () => {
		const parts = HARNESS.flatMap((g) => g.parts);
		const by = (name: string) => parts.find((p) => p.name === name)!;
		expect(parts).toHaveLength(18);
		expect(parts.filter((p) => p.tried === 0)).toHaveLength(7);
		expect(Math.max(...parts.map((p) => p.tried))).toBe(by("Tool Runtime").tried);
		expect(by("Tool Runtime").tried).toBe(37);
		expect([by("Coding Session").tried, by("Coding Session").kept]).toEqual([17, 9]);
		const best = parts.filter((p) => p.tried).sort((a, b) => b.kept / b.tried - a.kept / a.tried)[0];
		expect(best.name).toBe("Coding Session");
	});

	test("where each main run lies among the other tests of the untouched software", () => {
		const of = (name: string) => ({ main: MODELS.find((m) => m.name === name)!.runs[0], others: RETESTS.find((r) => r.name === name)!.scores });
		const deepseek = of("DeepSeek V4 Pro");
		expect(deepseek.main.after).toBeGreaterThan(Math.max(...deepseek.others));
		const sol = of("GPT-5.6-Sol");
		expect(sol.main.after).toBeLessThan(Math.max(...sol.others));
		expect(sol.main.after).toBeGreaterThan(Math.min(...sol.others));
		const opus = of("Claude Opus 5");
		expect(opus.others).toHaveLength(9);
		expect(opus.main.before).toBeLessThan(Math.min(...opus.others));
		expect(opus.main.after).toBeLessThan(Math.min(...opus.others));
	});
});

describe("the script in the article", () => {
	const code = article.match(/```python\n([\s\S]*?)```/)![1];
	test("uses the toy's tasks", () => {
		const list = code.match(/CHANCES = \[(.*)\]/)![1].split(",").map(Number);
		expect(list).toEqual(CHANCES);
	});

	test.skipIf(!Bun.which("python3"))("prints what the article says it prints", async () => {
		const said = article.match(/```text\n([\s\S]*?)```/)![1];
		const run = Bun.spawn(["python3", "-I", "-c", code]);
		expect(await new Response(run.stdout).text()).toBe(said);
	}, 30_000);
});
