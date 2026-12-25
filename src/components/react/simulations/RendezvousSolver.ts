/**
 * A small spacecraft trajectory solver, for the rendezvous simulation.
 *
 * The physics is real: Clohessy-Wiltshire relative motion in the orbital plane,
 * instant burns at fixed nodes, least total burn. The solver is ours, not the
 * paper's: sequential convexification reduced to damped least squares, small
 * enough to run while a slider moves. Requirements are enforced softly, by the
 * violation each node *reports*, which is the whole point. Two ways of writing
 * the same requirement report different violations, so they steer the solver to
 * different places.
 *
 * Units: metres and minutes. x is radial (up, away from Earth), y is along the
 * direction of travel. The target sits at the origin.
 */

export const STEP_MIN = 5;
export const NODES = 37; // three hours
const ORBIT_MIN = 95;
const n = (2 * Math.PI) / ORBIT_MIN;

export type Kind = "slow-zone" | "narrow-zone" | "quiet-window" | "keep-out" | "corridor" | "burn-gap";

export interface Mission {
	id: string;
	kind: Kind;
	/** what the engineer typed */
	request: string;
	short: string;
	goal: "dock" | "pass";
	/** metres: trigger radius or keep-out radius */
	radius?: number;
	/** metres above or below the approach line */
	halfWidth?: number;
	/** metres per minute */
	limit?: number;
	/** node range, inclusive, in which burns are banned */
	quiet?: [number, number];
	/** least number of nodes between two burns */
	gap?: number;
}

export interface Rules {
	/** "use a switch, not a minimum" */
	useSwitch: boolean;
	/** "a time window includes both of its edges" */
	closedWindows: boolean;
}

export interface Flight {
	x: Float64Array;
	y: Float64Array;
	/** speed on arrival at each node, m/min */
	speed: Float64Array;
	range: Float64Array;
	/** burn size at each node, m/min */
	burn: Float64Array;
	burnX: Float64Array;
	burnY: Float64Array;
	/** velocity just after each node's burn */
	after: [number, number][];
	fuel: number;
}

export interface Verdict {
	pass: boolean;
	/** nodes at which the requirement is broken */
	bad: boolean[];
	/** plain-language result */
	note: string;
	/** how far over, as a multiple of the limit where that means something */
	worst: number;
}

/** state transition over one step for [x, y, vx, vy] */
function transition(t: number): number[][] {
	const s = Math.sin(n * t);
	const c = Math.cos(n * t);
	return [
		[4 - 3 * c, 0, s / n, (2 * (1 - c)) / n],
		[6 * (s - n * t), 1, (2 * (c - 1)) / n, (4 * s - 3 * n * t) / n],
		[3 * n * s, 0, c, 2 * s],
		[6 * n * (c - 1), 0, -2 * s, 4 * c - 3],
	];
}

const mul = (a: number[][], b: number[][]) =>
	a.map((row) => b[0].map((_, j) => row.reduce((sum, v, k) => sum + v * b[k][j], 0)));

/** powers of the transition matrix, shared by every solve */
const POWERS: number[][][] = (() => {
	const step = transition(STEP_MIN);
	const out: number[][][] = [step.map((_, i) => step.map((__, j) => (i === j ? 1 : 0)))];
	for (let k = 1; k < NODES; k++) out.push(mul(step, out[k - 1]));
	return out;
})();

const START = [0, -100, 0, 0];
const VARS = 2 * (NODES - 1);

/** states at every node, before that node's burn */
function fly(u: Float64Array): number[][] {
	const step = POWERS[1];
	const states = [START.slice()];
	for (let k = 0; k < NODES - 1; k++) {
		const s = states[k];
		const after = [s[0], s[1], s[2] + u[2 * k], s[3] + u[2 * k + 1]];
		states.push(step.map((row) => row[0] * after[0] + row[1] * after[1] + row[2] * after[2] + row[3] * after[3]));
	}
	return states;
}

/** one soft requirement at one node: the violation it reports, and which way is downhill */
interface Report {
	node: number;
	value: number;
	/** gradient with respect to [x, y, vx, vy] at that node */
	grad: [number, number, number, number];
	weight: number;
}

const RANGE_UNIT = 100; // the solver's own unit of length, metres
const eps = 1e-6;

/** "inside R, stay under `limit`", written two ways */
export function slowZoneReport(range: number, speed: number, radius: number, limit: number, useSwitch: boolean) {
	const tooClose = (radius - range) / RANGE_UNIT;
	const tooFast = (speed - limit) / limit;
	if (useSwitch) return range <= radius ? { value: tooFast, term: "speed" as const } : { value: -1, term: "off" as const };
	return tooClose < tooFast ? { value: tooClose, term: "range" as const } : { value: tooFast, term: "speed" as const };
}

function reports(m: Mission, rules: Rules, s: number[][], held: boolean[] | null): Report[] {
	const out: Report[] = [];
	for (let k = 1; k < NODES; k++) {
		const [x, y, vx, vy] = s[k];
		const r = Math.hypot(x, y) + eps;
		const v = Math.hypot(vx, vy) + eps;

		if (m.kind === "slow-zone") {
			const { value, term } = slowZoneReport(held?.[k] ? 0 : r, v, m.radius!, m.limit!, rules.useSwitch);
			if (value <= -0.02 || term === "off") continue;
			out.push({
				node: k,
				value: term === "speed" ? value + 0.02 : value,
				grad:
					term === "speed"
						? [0, 0, vx / v / m.limit!, vy / v / m.limit!]
						: [-x / r / RANGE_UNIT, -y / r / RANGE_UNIT, 0, 0],
				weight: 40,
			});
		}

		// "inside R, stay within h of the approach line", with the same two ways to write it
		if (m.kind === "narrow-zone") {
			const tooClose = (m.radius! - r) / RANGE_UNIT;
			const tooWide = (Math.abs(x) - m.halfWidth! + 0.2) / m.halfWidth!;
			const wide = { node: k, value: tooWide, grad: [Math.sign(x) / m.halfWidth!, 0, 0, 0] as Report["grad"], weight: 200 };
			if (rules.useSwitch ? (held?.[k] || r <= m.radius! * 1.03) && tooWide > 0 : tooWide > 0 && tooWide <= tooClose) out.push(wide);
			else if (!rules.useSwitch && tooClose > 0 && tooClose < tooWide)
				out.push({ node: k, value: tooClose, grad: [-x / r / RANGE_UNIT, -y / r / RANGE_UNIT, 0, 0], weight: 40 });
		}

		if (m.kind === "keep-out") {
			const value = (m.radius! + 0.5 - r) / 10;
			if (value > 0) out.push({ node: k, value, grad: [-x / r / 10, -y / r / 10, 0, 0], weight: 400 });
		}

		if (m.kind === "corridor") {
			const value = (Math.abs(x) - (m.halfWidth! - 0.1)) / 5;
			if (value > 0) out.push({ node: k, value, grad: [Math.sign(x) / 5, 0, 0, 0], weight: 400 });
		}
	}
	return out;
}

/** is this node's burn banned, as the constraint was written? */
function banned(m: Mission, rules: Rules, k: number) {
	if (!m.quiet) return false;
	const [a, b] = m.quiet;
	return rules.closedWindows ? k >= a && k <= b : k > a && k < b;
}

/** solve A x = b in place, A symmetric positive definite */
function cholesky(A: Float64Array, b: Float64Array, size: number) {
	for (let j = 0; j < size; j++) {
		let d = A[j * size + j];
		for (let k = 0; k < j; k++) d -= A[j * size + k] ** 2;
		const root = Math.sqrt(Math.max(d, 1e-14));
		A[j * size + j] = root;
		for (let i = j + 1; i < size; i++) {
			let v = A[i * size + j];
			for (let k = 0; k < j; k++) v -= A[i * size + k] * A[j * size + k];
			A[i * size + j] = v / root;
		}
	}
	for (let i = 0; i < size; i++) {
		for (let k = 0; k < i; k++) b[i] -= A[i * size + k] * b[k];
		b[i] /= A[i * size + i];
	}
	for (let i = size - 1; i >= 0; i--) {
		for (let k = i + 1; k < size; k++) b[i] -= A[k * size + i] * b[k];
		b[i] /= A[i * size + i];
	}
}

export function solve(m: Mission, rules: Rules, iterations = 90, nudge = 0): Flight {
	const end = m.goal === "dock" ? [0, 0, 0, 0] : [0, 100, 0, 0];
	// `nudge` exists for the tests: browsers round differently in the last digit, and
	// no verdict may depend on that
	const u = new Float64Array(VARS).fill(nudge);
	const A = new Float64Array(VARS * VARS);
	const b = new Float64Array(VARS);
	const last = NODES - 1;
	const endWeight = [2e4, 2e4, 2e6, 2e6];
	/**
	 * A node sitting right on the zone's edge can flip in and out for ever. In the
	 * second half of the solve, a node that has been inside stays switched on.
	 */
	const held = Array.from({ length: NODES }, () => false);

	for (let it = 0; it < iterations; it++) {
		const s = fly(u);
		A.fill(0);
		b.fill(0);

		// one squared residual: w * (value + grad . delta)^2
		const add = (node: number, grad: ArrayLike<number>, value: number, weight: number) => {
			const row = new Float64Array(2 * node);
			for (let j = 0; j < node; j++) {
				const P = POWERS[node - j];
				for (let axis = 0; axis < 2; axis++) {
					let g = 0;
					for (let i = 0; i < 4; i++) g += grad[i] * P[i][2 + axis];
					row[2 * j + axis] = g;
				}
			}
			for (let i = 0; i < row.length; i++) {
				if (!row[i]) continue;
				b[i] -= weight * row[i] * value;
				for (let j = 0; j <= i; j++) A[i * VARS + j] += weight * row[i] * row[j];
			}
		};

		// arrive where the mission ends, at rest
		for (let i = 0; i < 4; i++) {
			const grad = [0, 0, 0, 0];
			grad[i] = 1;
			add(last, grad, s[last][i] - end[i], endWeight[i]);
		}
		// a path straight at the target can pass above it or below it. Below is the
		// natural way round for something catching up, so lean that way early on
		if (m.kind === "keep-out" && it < iterations * 0.4) {
			add(last / 2, [1, 0, 0, 0], s[last / 2][0] + m.radius! * 1.25, 1);
			add(last / 2, [0, 1, 0, 0], s[last / 2][1], 1);
		}
		// soft at first so the path can still change its mind, firm by the end
		const firm = 1.07 ** it;
		const settling = rules.useSwitch && NEEDS[m.kind] === "switch" && it > iterations * 0.4;
		if (settling) for (let k = 1; k < NODES; k++) held[k] ||= Math.hypot(s[k][0], s[k][1]) <= m.radius!;
		for (const r of reports(m, rules, s, settling ? held : null)) add(r.node, r.grad, r.value, r.weight * firm);

		// least total burn, by reweighting; plus a trust region that tightens
		const smooth = Math.max(0.0004, 0.8 ** it);
		const trust = 0.02 * 1.09 ** it;
		for (let k = 0; k < last; k++) {
			const size = Math.hypot(u[2 * k], u[2 * k + 1], smooth);
			const w = banned(m, rules, k) ? 1e6 : 0.6 / size;
			for (let axis = 0; axis < 2; axis++) {
				const i = 2 * k + axis;
				A[i * VARS + i] += w + trust;
				b[i] -= w * u[i];
			}
		}

		cholesky(A, b, VARS);
		// full steps overshoot the edge of a zone and rattle against it
		for (let i = 0; i < VARS; i++) u[i] += 0.6 * b[i];
	}

	const s = fly(u);
	const pick = (f: (row: number[], k: number) => number) => Float64Array.from(s, f);
	const burnAt = (k: number, axis: number) => (k < last ? u[2 * k + axis] : 0);
	const burn = Float64Array.from({ length: NODES }, (_, k) => Math.hypot(burnAt(k, 0), burnAt(k, 1)));
	return {
		x: pick((r) => r[0]),
		y: pick((r) => r[1]),
		speed: pick((r) => Math.hypot(r[2], r[3])),
		range: pick((r) => Math.hypot(r[0], r[1])),
		burn,
		burnX: Float64Array.from({ length: NODES }, (_, k) => burnAt(k, 0)),
		burnY: Float64Array.from({ length: NODES }, (_, k) => burnAt(k, 1)),
		after: s.map((r, k) => [r[2] + burnAt(k, 0), r[3] + burnAt(k, 1)]),
		fuel: burn.reduce((a, v) => a + v, 0),
	};
}

/** burns smaller than this are solver dust, not manoeuvres: 0.6 cm/min */
export const DUST = 0.006;

/**
 * The grader. It never sees how a requirement was written, only where the
 * spacecraft went, and it reads the request literally: windows include their edges.
 */
export function grade(m: Mission, f: Flight): Verdict {
	const bad = Array.from({ length: NODES }, () => false);
	let worst = 0;
	const flag = (k: number, over: number) => {
		bad[k] = true;
		worst = Math.max(worst, over);
	};

	if (m.kind === "slow-zone") {
		for (let k = 1; k < NODES; k++)
			if (f.range[k] <= m.radius! && f.speed[k] > m.limit! * 1.02) flag(k, f.speed[k] / m.limit!);
	}
	if (m.kind === "narrow-zone") {
		for (let k = 1; k < NODES; k++)
			if (f.range[k] <= m.radius! && Math.abs(f.x[k]) > m.halfWidth! + 0.02) flag(k, Math.abs(f.x[k]) / m.halfWidth!);
	}
	if (m.kind === "keep-out") {
		for (let k = 1; k < NODES; k++) if (f.range[k] < m.radius! - 0.02) flag(k, m.radius! - f.range[k]);
	}
	if (m.kind === "corridor") {
		for (let k = 1; k < NODES; k++) if (Math.abs(f.x[k]) > m.halfWidth! + 0.02) flag(k, Math.abs(f.x[k]) - m.halfWidth!);
	}
	if (m.kind === "quiet-window") {
		const [a, b] = m.quiet!;
		for (let k = a; k <= b; k++) if (f.burn[k] > DUST) flag(k, f.burn[k]);
	}
	if (m.kind === "burn-gap") {
		let last = -Infinity;
		for (let k = 0; k < NODES; k++) {
			if (f.burn[k] <= DUST) continue;
			if (k - last < m.gap!) flag(k, m.gap! - (k - last));
			last = k;
		}
	}

	const at = bad.filter(Boolean).length;
	const pass = at === 0;
	const note = pass
		? "Every check passed"
		: {
				"slow-zone": `Reached ${worst.toFixed(worst < 3 ? 1 : 0)} times the speed limit inside the zone`,
				"narrow-zone": `Strayed ${(worst * m.halfWidth!).toFixed(0)} m off the approach line inside the zone`,
				"keep-out": `Came ${worst.toFixed(0)} m too close`,
				corridor: `Left the band by ${worst.toFixed(0)} m`,
				"quiet-window": `Fired the engine at ${clock(bad.indexOf(true))}, right on the edge of the quiet window`,
				"burn-gap": `Fired again too soon, ${at === 1 ? "once" : `${at} times`}`,
			}[m.kind];
	return { pass, bad, note, worst };
}

/** the path between nodes too: a coasting spacecraft curves */
export function trace(f: Flight, parts = 6): { x: number; y: number; at: number }[] {
	const out: { x: number; y: number; at: number }[] = [];
	const hops = Array.from({ length: parts }, (_, i) => transition((STEP_MIN * i) / parts));
	for (let k = 0; k < NODES - 1; k++) {
		const v = f.after[k];
		for (let i = 0; i < parts; i++) {
			const [a, b] = hops[i];
			const s = [f.x[k], f.y[k], v[0], v[1]];
			out.push({
				x: a[0] * s[0] + a[1] * s[1] + a[2] * s[2] + a[3] * s[3],
				y: b[0] * s[0] + b[1] * s[1] + b[2] * s[2] + b[3] * s[3],
				at: k + i / parts,
			});
		}
	}
	out.push({ x: f.x[NODES - 1], y: f.y[NODES - 1], at: NODES - 1 });
	return out;
}

export const clock = (node: number) =>
	`${Math.floor((node * STEP_MIN) / 60)}:${String(Math.round(node * STEP_MIN) % 60).padStart(2, "0")}`;

export type KnobKey = "radius" | "limit" | "halfWidth" | "quietFrom" | "quietTo" | "gap";
export interface Knob {
	key: KnobKey;
	label: string;
	min: number;
	max: number;
	step: number;
	show: (v: number) => string;
}

const metres = (v: number) => `${v} m`;
const crawl = (v: number) => `${Math.round(v * 100)} cm per minute`;

/** which of the two rules, if either, a mission depends on */
export const NEEDS: Record<Kind, "switch" | "window" | "none" | "unknown"> = {
	"slow-zone": "switch",
	"narrow-zone": "switch",
	"quiet-window": "window",
	"keep-out": "none",
	corridor: "none",
	"burn-gap": "unknown",
};

/** Missions 1 and 2 are worded as in the paper. The other six are ours, one per kind of requirement. */
export const MISSIONS: (Mission & { knobs: Knob[] })[] = [
	{
		id: "slow-18",
		kind: "slow-zone",
		goal: "dock",
		short: "Slow final approach",
		request:
			"We need a slow final approach. Plan a docking in which the chaser’s speed relative to the target is at most 15 cm per minute at any range under 18 m.",
		radius: 18,
		limit: 0.15,
		knobs: [
			{ key: "radius", label: "Slow zone reaches out to", min: 8, max: 22, step: 1, show: metres },
			{ key: "limit", label: "Speed limit inside it", min: 0.15, max: 0.6, step: 0.05, show: crawl },
		],
	},
	{
		id: "slow-8",
		kind: "slow-zone",
		goal: "dock",
		short: "Crawl the last 8 m",
		request: "Dock with the target. Closer than 8 m, the relative speed can never be above 10 cm per minute.",
		radius: 8,
		limit: 0.1,
		knobs: [
			{ key: "radius", label: "Slow zone reaches out to", min: 6, max: 14, step: 1, show: metres },
			{ key: "limit", label: "Speed limit inside it", min: 0.1, max: 0.4, step: 0.05, show: crawl },
		],
	},
	{
		id: "narrow",
		kind: "narrow-zone",
		goal: "dock",
		short: "Straight in from 40 m",
		request: "Dock with the target. Inside 40 m, stay within 3 m of the approach line.",
		radius: 40,
		halfWidth: 3,
		knobs: [
			{ key: "radius", label: "Straight from", min: 20, max: 60, step: 5, show: metres },
			{ key: "halfWidth", label: "Room on either side", min: 2, max: 6, step: 1, show: metres },
		],
	},
	{
		id: "quiet-end",
		kind: "quiet-window",
		goal: "pass",
		short: "Quiet last quarter",
		request: "Overtake the target and stop 100 m ahead of it. No burns in the last quarter of the flight.",
		quiet: [27, 36],
		knobs: [{ key: "quietFrom", label: "Engine off from", min: 18, max: 32, step: 1, show: clock }],
	},
	{
		id: "quiet-start",
		kind: "quiet-window",
		goal: "dock",
		short: "Quiet first half hour",
		request: "Dock with the target, but keep the engine off for the first 30 minutes.",
		quiet: [0, 6],
		knobs: [{ key: "quietTo", label: "Engine off until", min: 2, max: 16, step: 1, show: clock }],
	},
	{
		id: "keep-out",
		kind: "keep-out",
		goal: "pass",
		short: "Pass at a distance",
		request: "Overtake the target and never get closer than 30 m to it.",
		radius: 30,
		knobs: [{ key: "radius", label: "Never closer than", min: 15, max: 45, step: 5, show: metres }],
	},
	{
		id: "corridor",
		kind: "corridor",
		goal: "pass",
		short: "Pass inside a band",
		request: "Overtake the target without going more than 12 m above or below its path.",
		halfWidth: 12,
		knobs: [{ key: "halfWidth", label: "Never higher or lower than", min: 6, max: 18, step: 1, show: metres }],
	},
	{
		id: "burn-gap",
		kind: "burn-gap",
		goal: "pass",
		short: "Rest between burns",
		request: "Overtake the target, leaving at least 45 minutes between burns.",
		gap: 9,
		knobs: [{ key: "gap", label: "Rest for at least", min: 3, max: 15, step: 1, show: clock }],
	},
];

export type Tweaks = Partial<Record<KnobKey, number>>;

export function knobValue(m: Mission, key: KnobKey): number {
	if (key === "quietFrom") return m.quiet![0];
	if (key === "quietTo") return m.quiet![1];
	return m[key]!;
}

export function tweak<M extends Mission>(m: M, t: Tweaks | undefined): M {
	if (!t) return m;
	const { quietFrom, quietTo, ...rest } = t;
	const quiet = m.quiet && ([quietFrom ?? m.quiet[0], quietTo ?? m.quiet[1]] as [number, number]);
	return { ...m, ...rest, quiet };
}
