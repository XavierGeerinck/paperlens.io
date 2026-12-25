/**
 * Loops that rewrite loops, for the Multivac-RSI simulation.
 *
 * A toy of the structure, not of the platform. One search looks for the highest
 * point of a map by trying a random step from the best place it knows.
 *
 *   Loop 1 changes the answer: try a step, keep it if it is higher.
 *   Loop 2 changes the method: when loop 1 is stuck, change how far it steps.
 *   Loop 3 changes the rule for changing the method: when loop 2's rule is not
 *          helping either, turn it around and start over.
 *
 * Every depth gets the same number of tries. The upper loops never see the map,
 * only whether the record moved.
 */

/** the site's seeded generator: mulberry32 */
export function rng(seed: number) {
	let a = seed >>> 0;
	return () => {
		a = (a + 0x6d2b79f5) >>> 0;
		let t = a;
		t = Math.imul(t ^ (t >>> 15), t | 1);
		t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
		return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
	};
}

export type LandscapeId = "smooth" | "islands";

interface Peak {
	x: number;
	y: number;
	h: number;
	w: number;
}

export interface Landscape {
	id: LandscapeId;
	label: string;
	peaks: Peak[];
	start: [number, number];
}

export const LANDSCAPES: Record<LandscapeId, Landscape> = {
	smooth: {
		id: "smooth",
		label: "One smooth hill",
		start: [0.16, 0.2],
		peaks: [{ x: 0.7, y: 0.66, h: 100, w: 0.34 }],
	},
	islands: {
		id: "islands",
		label: "Separate peaks",
		start: [0.13, 0.2],
		peaks: [
			{ x: 0.2, y: 0.27, h: 42, w: 0.07 },
			{ x: 0.46, y: 0.24, h: 60, w: 0.07 },
			{ x: 0.56, y: 0.58, h: 78, w: 0.07 },
			{ x: 0.85, y: 0.76, h: 100, w: 0.08 },
			{ x: 0.2, y: 0.7, h: 50, w: 0.08 },
		],
	},
};

export function height(map: Landscape, x: number, y: number) {
	let best = 0;
	for (const p of map.peaks) {
		const d = ((x - p.x) ** 2 + (y - p.y) ** 2) / (2 * p.w * p.w);
		best = Math.max(best, p.h * Math.exp(-d));
	}
	return best;
}

export const TRIES = 150;
const STEP_MIN = 0.004;
const STEP_MAX = 0.45;

export interface Settings {
	depth: 1 | 2 | 3;
	/** loop 2's first instinct when stuck: below 1 steps shrink, above 1 they grow */
	instinct: number;
	/** tries without a record before loop 2 steps in */
	patience: number;
}

export interface Try {
	x: number;
	y: number;
	score: number;
	record: boolean;
	/** the record after this try, and where it stands */
	best: number;
	bx: number;
	by: number;
	/** how far loop 1 steps, on this try */
	step: number;
	/** loop 2's rule in force on this try */
	rule: number;
	/** loops that stepped in just before this try */
	revisedMethod: boolean;
	revisedRule: boolean;
}

export const FIRST_STEP = 0.06;
/** changes of method that may fail before loop 3 questions the rule; doubles each time it does */
const RULE_PATIENCE = 2;

export function search(map: Landscape, s: Settings, seed: number, tries = TRIES): Try[] {
	const random = rng(seed);
	const normal = () => Math.sqrt(-2 * Math.log(1 - random())) * Math.cos(2 * Math.PI * random());
	let [bx, by] = map.start;
	let best = height(map, bx, by);
	let step = FIRST_STEP;
	let rule = s.instinct;
	let stuck = 0;
	let failed = 0;
	let allowed = RULE_PATIENCE;
	const out: Try[] = [];

	for (let i = 0; i < tries; i++) {
		let revisedMethod = false;
		let revisedRule = false;
		if (s.depth >= 2 && stuck >= s.patience) {
			if (s.depth === 3 && failed >= allowed) {
				// turn the rule around, start it from the original step, and give it longer to work
				rule = 1 / rule;
				step = FIRST_STEP;
				allowed *= 2;
				failed = 0;
				revisedRule = true;
			}
			step = Math.min(STEP_MAX, Math.max(STEP_MIN, step * rule));
			failed++;
			stuck = 0;
			revisedMethod = true;
		}

		const x = Math.min(1, Math.max(0, bx + step * normal()));
		const y = Math.min(1, Math.max(0, by + step * normal()));
		const score = height(map, x, y);
		const record = score > best + 0.05;
		if (record) {
			best = score;
			bx = x;
			by = y;
			stuck = 0;
			failed = 0;
		} else stuck++;
		out.push({ x, y, score, record, best, bx, by, step, rule, revisedMethod, revisedRule });
	}
	return out;
}

/** the record after each try, averaged over many runs */
export function average(map: Landscape, s: Settings, runs: number, tries = TRIES): number[] {
	const sum = new Array<number>(tries).fill(0);
	for (let r = 0; r < runs; r++) {
		const path = search(map, s, 1000 + r * 7919, tries);
		for (let i = 0; i < tries; i++) sum[i] += path[i].best;
	}
	return sum.map((v) => v / runs);
}
