/**
 * AlphaGo Zero's training loop on noughts and crosses.
 *
 * The parts are the paper's (Silver et al. 2017): a guess (move odds and a
 * score for every position), a tree search steered by that guess, games against
 * itself, and a guess that is pulled towards what the search preferred and
 * towards who actually won. Nothing but the rules is given.
 *
 * One thing is swapped. Go needs a neural network because no table could hold
 * its positions. This game has a few hundred once mirror images are merged, so
 * the guess is simply a table.
 */
import { rng } from "./NestedLoops";

/** 9 squares: 0 empty, 1 the player to move, -1 the other */
export type Board = number[];
export const EMPTY: Board = Array(9).fill(0);

const LINES = [
	[0, 1, 2],
	[3, 4, 5],
	[6, 7, 8],
	[0, 3, 6],
	[1, 4, 7],
	[2, 5, 8],
	[0, 4, 8],
	[2, 4, 6],
];
/** where each square goes under the eight turns and mirrors of the board */
const TURNS = (() => {
	const quarter = [6, 3, 0, 7, 4, 1, 8, 5, 2];
	const mirror = [2, 1, 0, 5, 4, 3, 8, 7, 6];
	const all: number[][] = [];
	let t = [0, 1, 2, 3, 4, 5, 6, 7, 8];
	for (let i = 0; i < 4; i++) {
		all.push(t, mirror.map((m) => t[m]));
		t = quarter.map((q) => t[q]);
	}
	return all;
})();

export const winningLine = (b: Board) => LINES.find((l) => b[l[0]] && b[l[0]] === b[l[1]] && b[l[1]] === b[l[2]]);
export const moves = (b: Board) => b.flatMap((v, i) => (v ? [] : [i]));
/** play a square and hand the board to the other side */
export const after = (b: Board, move: number): Board => b.map((v, i) => (i === move ? -1 : -v || 0));
/** for the player to move: -1 when the last move won, 0 for a draw, null while the game goes on */
export const result = (b: Board) => (winningLine(b) ? -1 : b.every((v) => v) ? 0 : null);

interface Guess {
	/** move odds, in the merged orientation */
	p: number[];
	/** expected result for the player to move */
	v: number;
}
export interface Brain {
	table: Map<string, Guess>;
	games: number;
	random: () => number;
}
export const newborn = (seed = 1): Brain => ({ table: new Map(), games: 0, random: rng(seed) });

/** mirror images share one entry; the turn that gets there is worked out once per board */
const seenBefore = new Map<number, { key: string; turn: number[] }>();
function merged(b: Board) {
	let code = 0;
	for (const v of b) code = code * 3 + v + 1;
	const hit = seenBefore.get(code);
	if (hit) return hit;
	let key = "";
	let turn = TURNS[0];
	for (const t of TURNS) {
		const k = t.map((i) => b[i] + 1).join("");
		if (k > key) {
			key = k;
			turn = t;
		}
	}
	const found = { key, turn };
	seenBefore.set(code, found);
	return found;
}

/** the untrained guess: every open square equally likely, and no idea who is winning */
export function guess(brain: Brain, b: Board): Guess {
	const open = moves(b);
	const { key, turn } = merged(b);
	const known = brain.table.get(key);
	const p = Array(9).fill(0);
	if (!known) for (const m of open) p[m] = 1 / open.length;
	else turn.forEach((square, i) => (p[square] = known.p[i]));
	return { p, v: known?.v ?? 0 };
}

function learn(brain: Brain, b: Board, target: number[], won: number, rate: number) {
	const { key, turn } = merged(b);
	const now = guess(brain, b);
	brain.table.set(key, {
		p: turn.map((square) => now.p[square] + rate * (target[square] - now.p[square])),
		v: now.v + rate * (won - now.v),
	});
}

interface Node {
	board: Board;
	over: number | null;
	p: number[];
	open: number[];
	n: number[];
	w: number[];
	kids: (Node | null)[];
	visits: number;
}
const PULL = 1.6;

function grow(brain: Brain, board: Board): [Node, number] {
	const over = result(board);
	const { p, v } = guess(brain, board);
	const node = { board, over, p, open: over === null ? moves(board) : [], n: Array(9).fill(0), w: Array(9).fill(0), kids: Array(9).fill(null), visits: 0 };
	return [node, over ?? v];
}

/** one look down the tree; returns the value for the player to move at `node` */
function look(brain: Brain, node: Node): number {
	if (node.over !== null) return node.over;
	let best = -Infinity;
	let move = node.open[0];
	const spread = PULL * Math.sqrt(node.visits + 1);
	for (const m of node.open) {
		const u = (node.n[m] ? node.w[m] / node.n[m] : 0) + (spread * node.p[m]) / (1 + node.n[m]);
		if (u > best) {
			best = u;
			move = m;
		}
	}
	let value: number;
	const kid = node.kids[move];
	if (kid) value = -look(brain, kid);
	else {
		const [fresh, v] = grow(brain, after(node.board, move));
		node.kids[move] = fresh;
		value = -v;
	}
	node.visits++;
	node.n[move]++;
	node.w[move] += value;
	return value;
}

/** how the looks were spread over the squares: AlphaGo Zero's better guess */
export function search(brain: Brain, board: Board, looks: number, noise = 0): number[] {
	const [root] = grow(brain, board);
	if (noise) {
		// a few squares get most of the noise, as with the paper's Dirichlet draw
		const draw = root.open.map(() => (-Math.log(1 - brain.random())) ** 3);
		const sum = draw.reduce((a, b) => a + b, 0) || 1;
		root.p = [...root.p];
		root.open.forEach((m, i) => (root.p[m] = (1 - noise) * root.p[m] + (noise * draw[i]) / sum));
	}
	for (let i = 0; i < looks; i++) look(brain, root);
	return root.n.map((n) => n / Math.max(1, looks));
}

export const top = (odds: number[], b: Board) => moves(b).reduce((a, m) => (odds[m] > odds[a] + 1e-9 ? m : a), moves(b)[0]);

export interface Settings {
	looks: number;
	rate: number;
	noise: number;
}
/** the paper mixes in 25% noise at the root of every self-play search; so does this */
export const DEFAULTS: Settings = { looks: 50, rate: 0.12, noise: 0.25 };

/** one game against itself, then learn from it */
export function selfPlay(brain: Brain, s: Settings = DEFAULTS) {
	const seen: { board: Board; odds: number[] }[] = [];
	let board = EMPTY;
	while (result(board) === null) {
		const odds = search(brain, board, s.looks, s.noise);
		seen.push({ board, odds });
		let r = brain.random();
		let move = top(odds, board);
		for (const m of moves(board)) {
			r -= odds[m];
			if (r <= 0) {
				move = m;
				break;
			}
		}
		board = after(board, move);
	}
	let won = result(board)!;
	for (const { board: b, odds } of seen.reverse()) {
		won = -won || 0;
		learn(brain, b, odds, won, s.rate);
	}
	brain.games++;
	return won;
}

/** its move: the favourite of the bare guess, or of the search when it may look ahead */
export const choose = (brain: Brain, b: Board, looks: number) => top(looks ? search(brain, b, looks) : guess(brain, b).p, b);

/**
 * Every way to beat it. The game is small enough to try them all: the brain
 * always plays its favourite move, the opponent tries every reply.
 */
export function holes(brain: Brain, looks: number) {
	const known = new Map<string, number>();
	let ways = 0;
	let lines = 0;
	/** the shortest defeat: who moved first, and every move */
	let example: { brainStarts: boolean; moves: number[] } | null = null;
	const walk = (b: Board, brainMoves: boolean, brainStarts: boolean, played: number[]) => {
		const r = result(b);
		if (r !== null) {
			lines++;
			if (r === -1 && brainMoves) {
				ways++;
				if (!example || played.length < example.moves.length) example = { brainStarts, moves: played };
			}
			return;
		}
		if (brainMoves) {
			const key = b.join("");
			let m = known.get(key);
			if (m === undefined) known.set(key, (m = choose(brain, b, looks)));
			walk(after(b, m), false, brainStarts, [...played, m]);
		} else for (const m of moves(b)) walk(after(b, m), true, brainStarts, [...played, m]);
	};
	walk(EMPTY, true, true, []);
	walk(EMPTY, false, false, []);
	return { ways, lines, example: example as { brainStarts: boolean; moves: number[] } | null };
}
