/**
 * A world of 20 scenes, seen by two AIs that never meet.
 *
 * Each AI is a JEPA in the idealised form that Balestriero and LeCun analyse
 * (arXiv:2610.39302, Proposition 1): pull the two halves of every training pair
 * together, while the map as a whole has to stay spread out. Nobody places the
 * dots by hand. One round of training is one pull and one spread, which settles
 * on the top directions of the graph the pairs draw.
 *
 * Scenes are related the way the corners of a dodecahedron are joined. For that
 * graph the three leading directions are the solid itself, so a map that has
 * learned the world is a shape anyone can recognise.
 */
import { rng } from "./NestedLoops";

export type V3 = [number, number, number];
/** three rows; applied as rows · v */
export type M3 = [V3, V3, V3];

export const SCENES = 20;
/** each scene is described in three ways of writing */
export const STYLES = 3;

// ---------------------------------------------------------------------------
// the world
// ---------------------------------------------------------------------------

const PHI = (1 + Math.sqrt(5)) / 2;

/** the corners of a dodecahedron, only used to find out which ones are neighbours */
const CORNERS: V3[] = (() => {
	const out: V3[] = [];
	for (const x of [-1, 1]) for (const y of [-1, 1]) for (const z of [-1, 1]) out.push([x, y, z]);
	for (const a of [-1, 1])
		for (const b of [-1, 1]) {
			out.push([0, a / PHI, b * PHI]);
			out.push([a / PHI, b * PHI, 0]);
			out.push([a * PHI, 0, b / PHI]);
		}
	return out;
})();

const apart = (a: V3, b: V3) => Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);

/** the 30 pairs of related scenes */
export const LINKS: [number, number][] = (() => {
	const out: [number, number][] = [];
	for (let i = 0; i < SCENES; i++) for (let j = i + 1; j < SCENES; j++) if (apart(CORNERS[i], CORNERS[j]) < 2 / PHI + 0.01) out.push([i, j]);
	return out;
})();

const NEIGHBOURS: number[][] = Array.from({ length: SCENES }, (_, i) => LINKS.flatMap(([a, b]) => (a === i ? [b] : b === i ? [a] : [])));

/** the 12 five-sided faces, each as a loop of scenes */
export const FACES: number[][] = (() => {
	const seen = new Map<string, number[]>();
	const walk = (path: number[]) => {
		if (path.length === 5) {
			if (NEIGHBOURS[path[4]].includes(path[0])) {
				const key = [...path].sort((a, b) => a - b).join();
				if (!seen.has(key)) seen.set(key, path);
			}
			return;
		}
		for (const n of NEIGHBOURS[path[path.length - 1]]) if (!path.includes(n)) walk([...path, n]);
	};
	for (let i = 0; i < SCENES; i++) walk([i]);
	return [...seen.values()];
})();

// ---------------------------------------------------------------------------
// what counts as a pair
// ---------------------------------------------------------------------------

/**
 * good: two descriptions of the same or a related scene, by any two writers.
 * bad:  two pieces of one description, which also share its writer's style.
 */
export type Pairs = "good" | "bad";

/** how often the two halves of a good pair show two different, related scenes */
export const LINKED = 0.6;
/** pieces of a description blur the scene a little more than the style */
const BLURRED = 0.8;
/** style of writing that two pieces of one description still share, 1 being all of it */
const STYLE_KEPT = 0.9;
const STYLE_KEPT_2 = 3 * STYLE_KEPT - 2;

/** one dot of a map: a scene in one style of writing */
export const dotOf = (scene: number, style: number) => scene * STYLES + style;
export const sceneOf = (dot: number) => Math.floor(dot / STYLES);

/** three scenes given a name; far enough apart that they fix the turn between two maps on their own */
export const NAMED = [
	{ scene: 7, name: "dog on a beach" },
	{ scene: 4, name: "red bus" },
	{ scene: 2, name: "birthday cake" },
];

/** how likely a pair joins two styles, for pieces of one description */
const STYLE_KERNEL: number[][] = (() => {
	const u = [1, 0, -1].map((v) => v / Math.SQRT2);
	const w = [1, -2, 1].map((v) => v / Math.sqrt(6));
	return [0, 1, 2].map((i) => [0, 1, 2].map((j) => 1 / 3 + STYLE_KEPT * u[i] * u[j] + STYLE_KEPT_2 * w[i] * w[j]));
})();

/** where the other half of the pair sits on average, for every dot */
export function pull(map: V3[], pairs: Pairs, linked = LINKED): V3[] {
	const move = pairs === "good" ? linked : BLURRED;
	const byStyle: V3[] = map.map((_, dot) => {
		const scene = sceneOf(dot);
		const style = dot % STYLES;
		const sum: V3 = [0, 0, 0];
		for (let s = 0; s < STYLES; s++) {
			const weight = pairs === "good" ? 1 / STYLES : STYLE_KERNEL[style][s];
			for (let a = 0; a < 3; a++) sum[a] += weight * map[dotOf(scene, s)][a];
		}
		return sum;
	});
	return byStyle.map((here, dot) => {
		const style = dot % STYLES;
		const near = NEIGHBOURS[sceneOf(dot)];
		return [0, 1, 2].map((a) => {
			let sum = (1 - move) * here[a];
			for (const n of near) sum += (move / near.length) * byStyle[dotOf(n, style)][a];
			return sum;
		}) as V3;
	});
}

// ---------------------------------------------------------------------------
// small matrices
// ---------------------------------------------------------------------------

const mul = (a: M3, b: M3): M3 => a.map((row) => [0, 1, 2].map((j) => row[0] * b[0][j] + row[1] * b[1][j] + row[2] * b[2][j])) as M3;
const flip = (a: M3): M3 => [0, 1, 2].map((i) => [a[0][i], a[1][i], a[2][i]]) as M3;
export const det = (m: M3) =>
	m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1]) - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0]) + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]);
export const turn = (m: M3, v: V3): V3 => [0, 1, 2].map((i) => m[i][0] * v[0] + m[i][1] * v[1] + m[i][2] * v[2]) as V3;
export const compose = mul;
export const STILL: M3 = [
	[1, 0, 0],
	[0, 1, 0],
	[0, 0, 1],
];

/** eigenvalues and eigenvectors (as columns) of a symmetric matrix, by Jacobi rotations */
function eigen(input: M3): { values: V3; vectors: M3 } {
	let a = input.map((r) => [...r]) as M3;
	let v: M3 = STILL.map((r) => [...r]) as M3;
	for (let sweep = 0; sweep < 24; sweep++) {
		for (const [p, q] of [
			[0, 1],
			[0, 2],
			[1, 2],
		]) {
			if (Math.abs(a[p][q]) < 1e-14) continue;
			const angle = 0.5 * Math.atan2(2 * a[p][q], a[q][q] - a[p][p]);
			const r = STILL.map((row) => [...row]) as M3;
			r[p][p] = r[q][q] = Math.cos(angle);
			r[p][q] = Math.sin(angle);
			r[q][p] = -Math.sin(angle);
			a = mul(flip(r), mul(a, r));
			v = mul(v, r);
		}
	}
	return { values: [a[0][0], a[1][1], a[2][2]], vectors: v };
}

/** centred, and equally spread in every direction: the rule that stops a map from collapsing to a point */
export function spread(map: V3[]): V3[] {
	const mean = [0, 1, 2].map((a) => map.reduce((n, p) => n + p[a], 0) / map.length);
	const at = map.map((p) => p.map((v, a) => v - mean[a]) as V3);
	const cov = [0, 1, 2].map((i) => [0, 1, 2].map((j) => at.reduce((n, p) => n + p[i] * p[j], 0) / at.length)) as M3;
	const { values, vectors } = eigen(cov);
	const scaled = vectors.map((row) => row.map((v, j) => v / Math.sqrt(Math.max(values[j], 1e-12)))) as M3;
	// the symmetric square root, so that a map does not spin while it learns
	const fix = mul(scaled, flip(vectors));
	return at.map((p) => turn(fix, p));
}

// ---------------------------------------------------------------------------
// training
// ---------------------------------------------------------------------------

/** dots scattered at random: an AI that has not learned anything */
export function scatter(seed: number): V3[] {
	const random = rng(seed);
	const normal = () => Math.sqrt(-2 * Math.log(1 - random())) * Math.cos(2 * Math.PI * random());
	return spread(Array.from({ length: SCENES * STYLES }, () => [normal(), normal(), normal()] as V3));
}

export const train = (map: V3[], pairs: Pairs, linked = LINKED): V3[] => spread(pull(map, pairs, linked));

/** every round of one AI's training, the untrained map first */
export function learn(seed: number, pairs: Pairs, rounds: number, linked = LINKED): V3[][] {
	const all = [scatter(seed)];
	while (all.length <= rounds) all.push(train(all[all.length - 1], pairs, linked));
	return all;
}

/** average squared distance between the halves of a pair; 0 is a perfect score */
export function pairLoss(map: V3[], pairs: Pairs, linked = LINKED): number {
	const other = pull(map, pairs, linked);
	return (2 * map.reduce((n, p, i) => n + p[0] * (p[0] - other[i][0]) + p[1] * (p[1] - other[i][1]) + p[2] * (p[2] - other[i][2]), 0)) / map.length;
}

/** the share of a map that depends on the scene and not on the writing: the paper's scene-explained fraction */
export function sceneShare(map: V3[]): number {
	const means = Array.from({ length: SCENES }, (_, s) => [0, 1, 2].map((a) => [0, 1, 2].reduce((n, k) => n + map[dotOf(s, k)][a], 0) / STYLES) as V3);
	const cov = [0, 1, 2].map((i) => [0, 1, 2].map((j) => means.reduce((n, p) => n + p[i] * p[j], 0) / SCENES)) as M3;
	return eigen(cov).values.reduce((n, v) => n + Math.sqrt(Math.max(v, 0)), 0) / 3;
}

// ---------------------------------------------------------------------------
// laying one map over the other
// ---------------------------------------------------------------------------

/**
 * The turn that brings `moving` closest to `fixed` (orthogonal Procrustes, by
 * Kabsch). With `mirror`, a mirror image is allowed too, as it is in the paper.
 */
export function bestTurn(fixed: V3[], moving: V3[], mirror = false, scenes?: number[]): M3 {
	const use = fixed.map((_, i) => i).filter((i) => !scenes || scenes.includes(sceneOf(i)));
	const h = [0, 1, 2].map((i) => [0, 1, 2].map((j) => use.reduce((n, d) => n + fixed[d][i] * moving[d][j], 0))) as M3;
	const { values, vectors } = eigen(mul(flip(h), h));
	const order = [0, 1, 2].sort((a, b) => values[b] - values[a]);
	const v = order.map((o) => [vectors[0][o], vectors[1][o], vectors[2][o]] as V3);
	const unit = (p: V3): V3 => {
		const l = Math.hypot(...p) || 1;
		return [p[0] / l, p[1] / l, p[2] / l];
	};
	const cross = (a: V3, b: V3): V3 => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
	const u0 = unit(turn(h, v[0]));
	const raw = turn(h, v[1]);
	const along = raw[0] * u0[0] + raw[1] * u0[1] + raw[2] * u0[2];
	const u1 = unit([raw[0] - along * u0[0], raw[1] - along * u0[1], raw[2] - along * u0[2]]);
	const u2 = cross(u0, u1);
	const third = cross(v[0], v[1]);
	const image = turn(h, third);
	// the last direction is free to flip only when a mirror image is allowed
	const sign = mirror && image[0] * u2[0] + image[1] * u2[1] + image[2] * u2[2] < 0 ? -1 : 1;
	return [0, 1, 2].map((i) => [0, 1, 2].map((j) => u0[i] * v[0][j] + u1[i] * v[1][j] + sign * u2[i] * third[j])) as M3;
}

/** squared distance between matching dots, as a share of the most it can be: 0 is a perfect fit, 1 is nothing in common */
export function mismatch(fixed: V3[], moving: V3[], by: M3 = STILL): number {
	let sum = 0;
	for (let i = 0; i < fixed.length; i++) {
		const p = turn(by, moving[i]);
		sum += (fixed[i][0] - p[0]) ** 2 + (fixed[i][1] - p[1]) ** 2 + (fixed[i][2] - p[2]) ** 2;
	}
	return sum / fixed.length / 6;
}

/** the three scenes nearest to each scene on a map, judged from one description per scene */
function nearest(map: V3[]): number[][] {
	return Array.from({ length: SCENES }, (_, s) =>
		Array.from({ length: SCENES }, (_, t) => t)
			.filter((t) => t !== s)
			.map((t) => ({ t, d: apart(map[dotOf(s, 1)], map[dotOf(t, 1)]) }))
			.sort((a, b) => a.d - b.d)
			.slice(0, 3)
			.map((n) => n.t),
	);
}

/** how many of each scene's three closest scenes are the same on both maps: the paper's mutual nearest neighbours */
export function shared(a: V3[], b: V3[]): number {
	const other = nearest(b);
	return nearest(a).reduce((n, near, s) => n + near.filter((t) => other[s].includes(t)).length, 0) / (SCENES * 3);
}

/** a turn of `angle` radians about an axis */
export function about(axis: V3, angle: number): M3 {
	const l = Math.hypot(...axis) || 1;
	const [x, y, z] = axis.map((v) => v / l);
	const c = Math.cos(angle);
	const s = Math.sin(angle);
	const t = 1 - c;
	return [
		[t * x * x + c, t * x * y - s * z, t * x * z + s * y],
		[t * x * y + s * z, t * y * y + c, t * y * z - s * x],
		[t * x * z - s * y, t * y * z + s * x, t * z * z + c],
	];
}

/** the axis and angle of a turn, so that it can be done a little at a time */
export function axisAngle(m: M3): { axis: V3; angle: number } {
	const angle = Math.acos(Math.min(1, Math.max(-1, (m[0][0] + m[1][1] + m[2][2] - 1) / 2)));
	if (angle < 1e-6) return { axis: [0, 1, 0], angle: 0 };
	if (Math.PI - angle < 1e-4) {
		// half a turn: the axis is the column of m + 1 that is longest
		const cols = [0, 1, 2].map((j) => [0, 1, 2].map((i) => m[i][j] + (i === j ? 1 : 0)) as V3);
		return { axis: cols.sort((a, b) => Math.hypot(...b) - Math.hypot(...a))[0], angle };
	}
	return { axis: [m[2][1] - m[1][2], m[0][2] - m[2][0], m[1][0] - m[0][1]], angle };
}

// ---------------------------------------------------------------------------
// two AIs
// ---------------------------------------------------------------------------

export interface Meeting {
	photos: V3[][];
	texts: V3[][];
	/** the turn that fits the finished text map to the finished photo map */
	fit: M3;
}

/**
 * Trains both AIs from their own random start. A mirrored map is as good a
 * solution as any other, but nobody can turn a left hand into a right one on
 * screen, so a mirrored start is swapped for its reflection before training.
 */
export function meet(seed: number, pairs: Pairs, rounds: number): Meeting {
	const photos = learn(seed * 2 + 1, "good", rounds);
	let texts = learn(seed * 2 + 2, pairs, rounds);
	if (det(bestTurn(photos[rounds], texts[rounds], true)) < 0) texts = texts.map((map) => map.map(([x, y, z]) => [-x, y, z] as V3));
	return { photos, texts, fit: bestTurn(photos[rounds], texts[rounds]) };
}
