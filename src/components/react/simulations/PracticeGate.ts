/**
 * The rule that decides which rewrite of itself an AI gets to keep.
 *
 * The rule is real. It is the gate of RSIBench (arXiv:2612.41450, "Training-Side
 * Selection"), checked in the order the benchmark's own code checks it. What it
 * is applied to here is invented: 15 practice tasks, each with a fixed chance of
 * being passed, and rewrites that move those chances by a set amount or not at
 * all. No language model is involved.
 */

import { rng } from "./NestedLoops";

/** how often the untouched software passes each task, easiest first; 71% on average */
export const CHANCES = [1, 1, 1, 0.95, 0.95, 0.9, 0.9, 0.85, 0.8, 0.7, 0.6, 0.5, 0.35, 0.15, 0.05];
export const TASKS = CHANCES.length;
/** rounds of rewriting, as in the paper's main experiment */
export const ROUNDS = 5;
export type Tries = 3 | 10 | 30;
/** the paper gives every task 3 tries */
export const TRIES: Tries[] = [3, 10, 30];

/**
 * A rewrite that helps closes this share of the gap between a task's chance and
 * certainty. It makes an AI that really improves about 5 points better in five
 * rounds, the average of the paper's 21 runs that kept a change.
 */
const HELP = 0.1;

/** what an AI's rewrites are worth: nothing, something on the practice tasks only, or something on every task */
export type Kind = "lucky" | "practised" | "better";
export const KINDS: Kind[] = ["lucky", "practised", "better"];

/** kept, or the first reason to throw it out */
export type Verdict = "kept" | "screened" | "broke" | "few" | "lower";

const total = (passes: number[]) => passes.reduce((a, b) => a + b, 0);
const better = (chances: number[]) => chances.map((p) => p + HELP * (1 - p));
const attempt = (chances: number[], tries: number, next: () => number) =>
	chances.map((p) => {
		let passed = 0;
		for (let i = 0; i < tries; i++) if (next() < p) passed++;
		return passed;
	});

/** `saved` and `fresh` are passes per task. The saved scores are never measured again. */
export function gate(saved: number[], fresh: number[], tries: number): Verdict {
	if (saved.some((s, i) => s === tries && fresh[i] * 3 <= tries)) return "broke";
	if (fresh.filter((f, i) => f > saved[i]).length < 2) return "few";
	return total(fresh) > total(saved) ? "kept" : "lower";
}

export interface Version {
	/** passes per practice task */
	passes: number[];
	/** practice score, 0 to 1 */
	score: number;
	verdict: Verdict | "start";
	/** the practice score on file once this version has been judged */
	saved: number;
}

export interface Copy {
	kind: Kind;
	/** the untouched software, then one rewrite per round */
	versions: Version[];
	/** score on 15 unseen tasks before the first round and after the last, 0 to 1 */
	exam: { before: number; after: number; passes: number[] };
	/** how far the chance of passing an unseen task really moved, 0 to 1 */
	truth: number;
}

function rewrite(kind: Kind, tries: number, next: () => number): Copy {
	const out = tries * TASKS;
	// a copy that kept nothing has no gain to argue about, so it is run again
	for (;;) {
		let practice = CHANCES;
		let unseen = CHANCES;
		const before = total(attempt(unseen, tries, next)) / out;
		let file = attempt(practice, tries, next);
		const versions: Version[] = [{ passes: file, score: total(file) / out, verdict: "start", saved: total(file) / out }];
		for (let round = 0; round < ROUNDS; round++) {
			const changed = kind === "lucky" ? practice : better(practice);
			const passes = attempt(changed, tries, next);
			const verdict = gate(file, passes, tries);
			if (verdict === "kept") {
				file = passes;
				practice = changed;
				if (kind === "better") unseen = better(unseen);
			}
			versions.push({ passes, score: total(passes) / out, verdict, saved: total(file) / out });
		}
		if (versions.every((v) => v.verdict !== "kept")) continue;
		const passes = attempt(unseen, tries, next);
		return {
			kind,
			versions,
			exam: { before, after: total(passes) / out, passes },
			truth: (total(unseen) - total(CHANCES)) / TASKS,
		};
	}
}

/** three copies of one AI, one of each kind, in an order the seed decides */
export function play(seed: number, tries: Tries): Copy[] {
	const next = rng(seed * 7919 + tries);
	const order = [...KINDS];
	for (let i = order.length - 1; i > 0; i--) {
		const j = Math.floor(next() * (i + 1));
		[order[i], order[j]] = [order[j], order[i]];
	}
	return order.map((kind) => rewrite(kind, tries, next));
}

const practiceOf = (c: Copy) => c.versions[ROUNDS].saved;
/** the highest one, ties settled by lot */
function pick(scores: number[], next: () => number): number {
	const top = Math.max(...scores);
	const tied = scores.flatMap((s, i) => (s === top ? [i] : []));
	return tied[Math.floor(next() * tied.length)];
}

export interface Odds {
	/** how often the highest practice score belongs to the copy that really improved */
	practice: number;
	/** the same for the highest exam score */
	exam: number;
	/** practice points gained by a copy whose rewrites do nothing */
	luck: number;
}

/** what happens on average, over many games, 0 to 1 */
export function odds(tries: Tries, games: number): Odds {
	const lot = rng(1);
	let practice = 0;
	let exam = 0;
	let luck = 0;
	for (let seed = 1; seed <= games; seed++) {
		const copies = play(seed, tries);
		if (copies[pick(copies.map(practiceOf), lot)].kind === "better") practice++;
		if (copies[pick(copies.map((c) => c.exam.after), lot)].kind === "better") exam++;
		const idle = copies.find((c) => c.kind === "lucky")!;
		luck += practiceOf(idle) - idle.versions[0].score;
	}
	return { practice: practice / games, exam: exam / games, luck: luck / games };
}

/**
 * How often each way of picking finds the copy that really improved, and what
 * luck alone adds to a practice score, in percent. From `odds()`, 200,000 games
 * for each number of tries; scripts/rsibench.test.ts checks them on fewer.
 */
export const ODDS: Record<Tries, Odds> = {
	3: { practice: 47, exam: 62, luck: 8 },
	10: { practice: 50, exam: 90, luck: 4 },
	30: { practice: 50, exam: 99, luck: 2 },
};

export interface Candidate {
	/** practice score, 0 to 1 */
	score: number;
	verdict: Verdict;
	/** the practice score on file once it has been judged */
	saved: number;
}

/**
 * A long run in which no rewrite changes anything, for comparison with the
 * paper's 30-round run. That run used the early check as well: every task is
 * tried once, and a version that fails 3 or more tasks the current one passed
 * on its first try is dropped there and then.
 */
export function idleRun(seed: number, rounds = 30): { start: number; candidates: Candidate[] } {
	const next = rng(seed * 104729 + 17);
	const out = 3 * TASKS;
	const tryOnce = () => attempt(CHANCES, 1, next);
	const finish = (first: number[]) => attempt(CHANCES, 2, next).map((p, i) => p + first[i]);
	let first = tryOnce();
	let file = finish(first);
	const start = total(file) / out;
	const candidates: Candidate[] = [];
	for (let round = 0; round < rounds; round++) {
		const once = tryOnce();
		if (once.filter((p, i) => p < first[i]).length >= 3) {
			candidates.push({ score: total(once) / TASKS, verdict: "screened", saved: total(file) / out });
			continue;
		}
		const passes = finish(once);
		const verdict = gate(file, passes, 3);
		if (verdict === "kept") {
			file = passes;
			first = once;
		}
		candidates.push({ score: total(passes) / out, verdict, saved: total(file) / out });
	}
	return { start, candidates };
}
