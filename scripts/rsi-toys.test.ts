/**
 * The two self-improvement entries make claims about what their simulations do.
 * These tests hold the simulations to them.
 */
import { describe, expect, test } from "bun:test";
import { LANDSCAPES, TRIES, average, search } from "../src/components/react/simulations/NestedLoops";
import { MISSIONS, NEEDS, grade, knobValue, solve, trace, tweak } from "../src/components/react/simulations/RendezvousSolver";

const passes = (useSwitch: boolean, closedWindows: boolean) =>
	MISSIONS.map((m) => grade(m, solve(m, { useSwitch, closedWindows })).pass);
const count = (list: boolean[]) => list.filter(Boolean).length;

describe("rendezvous solver", () => {
	test("each rule fixes its own kind of failure and breaks nothing", () => {
		expect(count(passes(false, false))).toBe(2);
		expect(count(passes(true, false))).toBe(5);
		expect(count(passes(false, true))).toBe(4);
		expect(count(passes(true, true))).toBe(7);
	});

	test("no verdict hangs on the last digit, which browsers round differently", () => {
		for (const m of MISSIONS)
			for (const useSwitch of [false, true])
				for (const closedWindows of [false, true]) {
					const rules = { useSwitch, closedWindows };
					const want = grade(m, solve(m, rules)).pass;
					for (const nudge of [1e-12, -1e-11, 1e-10, -1e-9, 1e-8, -1e-7, 1e-6])
						expect(`${m.id} ${grade(m, solve(m, rules, 90, nudge)).pass}`).toBe(`${m.id} ${want}`);
				}
	});

	test("the either/or version of the paper's request goes more than 20 times over", () => {
		const verdict = grade(MISSIONS[0], solve(MISSIONS[0], { useSwitch: false, closedWindows: false }));
		expect(verdict.worst).toBeGreaterThan(20);
		expect(verdict.worst).toBeLessThan(30);
	});

	test("every flight ends where the mission says, at rest", () => {
		for (const m of MISSIONS)
			for (const on of [false, true]) {
				const f = solve(m, { useSwitch: on, closedWindows: on });
				const end = trace(f).at(-1)!;
				expect(Math.hypot(end.x, end.y - (m.goal === "dock" ? 0 : 100))).toBeLessThan(0.05);
				expect(f.speed.at(-1)!).toBeLessThan(0.001);
			}
	});

	test("with the rules on, every slider position is still solved", () => {
		const failed: string[] = [];
		for (const m of MISSIONS) {
			if (NEEDS[m.kind] === "unknown") continue;
			const [a, b] = m.knobs;
			for (let i = a.min; i <= a.max + 1e-9; i += a.step)
				for (let j = b ? b.min : 0; j <= (b ? b.max : 0) + 1e-9; j += b ? b.step : 1) {
					const it = tweak(m, { [a.key]: i, ...(b && { [b.key]: j }) });
					const v = grade(it, solve(it, { useSwitch: true, closedWindows: true }));
					if (!v.pass) failed.push(`${m.id} ${a.key}=${i.toFixed(2)} ${b ? `${b.key}=${j.toFixed(2)}` : ""}: ${v.note}`);
				}
			expect(knobValue(m, a.key)).toBeGreaterThanOrEqual(a.min);
		}
		expect(failed).toEqual([]);
	});
});

describe("nested loops", () => {
	const at = (map: keyof typeof LANDSCAPES, depth: 1 | 2 | 3, instinct: number) =>
		average(LANDSCAPES[map], { depth, instinct, patience: 4 }, 400).at(-1)!;

	test("a third loop rescues a cautious second loop", () => {
		expect(at("islands", 2, 0.5)).toBeLessThan(at("islands", 1, 0.5) + 1);
		expect(at("islands", 3, 0.5)).toBeGreaterThan(at("islands", 2, 0.5) + 15);
	});

	test("and costs something when the second loop was right all along", () => {
		expect(at("islands", 3, 2)).toBeLessThan(at("islands", 2, 2) - 5);
	});

	test("on a smooth hill one loop is enough", () => {
		expect(at("smooth", 1, 0.5)).toBeGreaterThan(99.5);
		expect(at("smooth", 1, 0.5)).toBeGreaterThanOrEqual(at("smooth", 2, 0.5));
		expect(at("smooth", 1, 0.5)).toBeGreaterThanOrEqual(at("smooth", 3, 0.5));
	});

	test("every depth gets the same number of tries, and runs repeat", () => {
		for (const depth of [1, 2, 3] as const) {
			const s = { depth, instinct: 0.5, patience: 4 };
			expect(search(LANDSCAPES.islands, s, 7)).toHaveLength(TRIES);
			expect(search(LANDSCAPES.islands, s, 7)).toEqual(search(LANDSCAPES.islands, s, 7));
		}
	});
});

test("the averages quoted in the Multivac-RSI article are the ones the simulation shows", async () => {
	const article = await Bun.file(new URL("../src/content/ideas/multivac-rsi.mdx", import.meta.url)).text();
	for (const [row, instinct] of [
		["Take smaller steps", 0.5],
		["Take bigger steps", 2],
	] as const) {
		const quoted = article.split("\n").find((l) => l.startsWith(`| ${row}`))!.split("|").slice(2, 5).map((c) => Number(c.replace(/\*/g, "")));
		const shown = ([1, 2, 3] as const).map((depth) => Math.round(average(LANDSCAPES.islands, { depth, instinct, patience: 4 }, 400)[TRIES - 1]));
		expect(quoted).toEqual(shown);
	}
});
