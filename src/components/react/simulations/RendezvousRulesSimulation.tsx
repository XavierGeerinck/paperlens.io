import React, { useCallback, useEffect, useMemo, useState } from "react";
import { Check, Pause, Play, RotateCcw, X } from "lucide-react";
import { useSimulation } from "../../../hooks/useSimulation";
import { Key, Tip, useWidth } from "../figures/parts";
import { SchematicButton } from "../SketchElements";
import {
	DUST,
	type Flight,
	MISSIONS,
	type Mission,
	NODES,
	type Rules,
	STEP_MIN,
	type Tweaks,
	type Verdict,
	clock,
	grade,
	knobValue,
	solve,
	trace,
	tweak,
} from "./RendezvousSolver";

// ---------------------------------------------------------------------------
// Eight mission requests, one rulebook.
//
// Real here: the orbital motion, the solver, the grader. Every path on screen
// is solved in the browser, and a mission fails because of where the solver
// takes it. Scripted here: the two agents. The "executor" writes a requirement
// one way without a rule and another way with it; the "improver" adds the rules
// in a fixed order. No success rate is modelled: the paper's are in the entry.
// ---------------------------------------------------------------------------

const LAST = NODES - 1;
const TICK = 50;
const FLIGHT_MS = 5200;
const HOLD_TICKS = 26;

interface Solved {
	mission: Mission;
	flight: Flight;
	path: { x: number; y: number; at: number }[];
	verdict: Verdict;
}

const cache = new Map<string, Solved>();
function fly(mission: Mission, rules: Rules): Solved {
	const { kind, goal, radius, limit, halfWidth, quiet, gap } = mission;
	const key = JSON.stringify([kind, goal, radius, limit, halfWidth, quiet, gap, rules.useSwitch, rules.closedWindows]);
	const hit = cache.get(key);
	if (hit) return hit;
	const flight = solve(mission, rules);
	const solved = { mission, flight, path: trace(flight), verdict: grade(mission, flight) };
	cache.set(key, solved);
	return solved;
}

const NO_RULES: Rules = { useSwitch: false, closedWindows: false };
const ALL_RULES: Rules = { useSwitch: true, closedWindows: true };

interface State extends Record<string, unknown> {
	/** how far into the flight, in nodes */
	t: number;
	hold: number;
	useSwitch: boolean;
	closedWindows: boolean;
	/** the improver is still adding rules on its own */
	auto: boolean;
}

const INITIAL: State = { t: 0, hold: 0, useSwitch: false, closedWindows: false, auto: true };

function tick(s: State): Partial<State> {
	if (s.t < LAST) return { t: Math.min(LAST, s.t + (LAST * TICK) / FLIGHT_MS) };
	if (!s.auto) return {};
	if (s.hold < HOLD_TICKS) return { hold: s.hold + 1 };
	if (!s.useSwitch) return { useSwitch: true, t: 0, hold: 0 };
	if (!s.closedWindows) return { closedWindows: true, t: 0, hold: 0 };
	return { auto: false };
}

// --- the view of space ------------------------------------------------------

interface Camera {
	x: (metresAlong: number) => number;
	y: (metresUp: number) => number;
	scale: number;
}

/** fits the mission with and without the rules, so switching a rule never moves the camera */
function cameraFor(m: Mission, paths: Solved["path"][], width: number, height: number, pad: number): Camera {
	const zone = m.kind === "slow-zone" || m.kind === "keep-out" ? m.radius! : 8;
	let [left, right, low, high] = [-104, zone, -zone, zone];
	for (const path of paths)
		for (const p of path) {
			left = Math.min(left, p.y);
			right = Math.max(right, p.y);
			low = Math.min(low, p.x);
			high = Math.max(high, p.x);
		}
	const scale = Math.min((width - 2 * pad) / (right - left), (height - 2 * pad) / (high - low));
	const midX = (left + right) / 2;
	const midY = (low + high) / 2;
	return {
		scale,
		x: (v) => width / 2 + (v - midX) * scale,
		y: (v) => height / 2 - (v - midY) * scale,
	};
}

const line = (path: Solved["path"], cam: Camera, from = 0, to = LAST) => {
	const inside = path.filter((p) => p.at >= from && p.at <= to);
	return inside.map((p, i) => `${i ? "L" : "M"}${cam.x(p.y).toFixed(1)},${cam.y(p.x).toFixed(1)}`).join("");
};

function positionAt(path: Solved["path"], t: number) {
	const per = (path.length - 1) / LAST;
	const i = Math.min(path.length - 1, Math.floor(t * per));
	const j = Math.min(path.length - 1, i + 1);
	const f = Math.min(1, t * per - i);
	return { x: path[i].x + (path[j].x - path[i].x) * f, y: path[i].y + (path[j].y - path[i].y) * f };
}

/** where the request says something applies */
const Zones: React.FC<{ m: Mission; cam: Camera; width: number; height: number; labels?: boolean }> = ({
	m,
	cam,
	width,
	height,
	labels,
}) => {
	const cx = cam.x(0);
	const cy = cam.y(0);
	const text = (x: number, y: number, words: string, anchor: "start" | "middle" = "middle") =>
		labels && (
			<text x={x} y={y} textAnchor={anchor} fontSize="14" fill="var(--fg2)">
				{words}
			</text>
		);
	if (m.kind === "slow-zone" || m.kind === "keep-out") {
		const r = m.radius! * cam.scale;
		return (
			<>
				<circle cx={cx} cy={cy} r={r} fill="var(--fg)" fillOpacity="0.09" stroke="var(--fg2)" strokeWidth="1" />
				{text(cx, cy - r - 9, m.kind === "slow-zone" ? `Slow zone, ${m.radius} m` : `Stay out, ${m.radius} m`)}
			</>
		);
	}
	if (m.kind === "narrow-zone") {
		const r = m.radius! * cam.scale;
		const h = m.halfWidth! * cam.scale;
		return (
			<>
				<circle cx={cx} cy={cy} r={r} fill="none" stroke="var(--bg3)" strokeWidth="1" />
				<rect x={cx - r} y={cy - h} width={r} height={2 * h} fill="var(--fg)" fillOpacity="0.13" />
				{text(cx - r + 4, cy - h - 9, `Stay in this lane, ${m.halfWidth} m either side`, "start")}
			</>
		);
	}
	if (m.kind === "corridor") {
		const h = m.halfWidth! * cam.scale;
		return (
			<>
				<rect x="0" y={cy - h} width={width} height={2 * h} fill="var(--fg)" fillOpacity="0.09" />
				{text(12, cy - h - 9 > 14 ? cy - h - 9 : cy + h + 20, `Stay in this band, ${m.halfWidth} m either side`, "start")}
			</>
		);
	}
	return null;
};

const Station: React.FC<{ x: number; y: number; s: number }> = ({ x, y, s }) => (
	<g transform={`translate(${x} ${y}) scale(${s})`} fill="var(--fg)">
		<rect x="-4" y="-5" width="8" height="10" rx="1.5" />
		<rect x="-2" y="-19" width="4" height="12" />
		<rect x="-2" y="7" width="4" height="12" />
		<rect x="-1" y="-8" width="2" height="16" />
	</g>
);

const STARS = Array.from({ length: 46 }, (_, i) => ({
	x: (i * 0.61803 + 0.13) % 1,
	y: (i * 0.3819 * 1.7 + (i % 7) * 0.09) % 1,
	r: i % 9 === 0 ? 1.1 : 0.6,
}));

const Space: React.FC<{ solved: Solved; ghost: Solved | null; paths: Solved["path"][]; t: number }> = ({
	solved,
	ghost,
	paths,
	t,
}) => {
	const [ref, width] = useWidth<HTMLDivElement>(680);
	const height = Math.round(Math.max(250, Math.min(390, width * 0.56)));
	const cam = useMemo(() => cameraFor(solved.mission, paths, width, height, 34), [solved.mission, paths, width, height]);
	const { mission, flight, path, verdict } = solved;
	const ship = positionAt(path, t);
	const node = Math.floor(t + 1e-6);
	const sinceBurn = t - node;
	const burning = node < LAST && flight.burn[node] > 0.02 && sinceBurn < 0.45;
	const plume = burning ? Math.min(34, 10 + Math.sqrt(flight.burn[node]) * 20) * (1 - sinceBurn) : 0;
	const push = burning ? [flight.burnX[node] / flight.burn[node], flight.burnY[node] / flight.burn[node]] : [0, 0];
	const heading = (() => {
		const ahead = positionAt(path, Math.min(LAST, t + 0.4));
		const [dx, dy] = [ahead.y - ship.y, -(ahead.x - ship.x)];
		return Math.hypot(dx, dy) < 0.05 ? 0 : (Math.atan2(dy, dx) * 180) / Math.PI;
	})();
	const quiet = mission.quiet;
	const bar = cam.scale * 20;

	return (
		<div ref={ref} className="relative">
			<svg
				width={width}
				height={height}
				className="block rounded-md"
				style={{ background: "var(--bg0h)" }}
				role="img"
				aria-label={`${mission.short}. ${verdict.pass ? "Passes" : "Fails"}: ${verdict.note}.`}
			>
				{STARS.map((s, i) => (
					<circle key={i} cx={s.x * width} cy={s.y * height} r={s.r} fill="var(--fg)" opacity="0.4" />
				))}
				<Zones m={mission} cam={cam} width={width} height={height} labels />
				<line x1="0" x2={width} y1={cam.y(0)} y2={cam.y(0)} stroke="var(--bg3)" strokeWidth="1" />

				{ghost && <path d={line(ghost.path, cam)} fill="none" stroke="var(--fg4)" strokeWidth="1.5" strokeDasharray="3 5" />}
				<path d={line(path, cam)} fill="none" stroke="var(--c)" strokeWidth="1.5" opacity="0.28" />
				<path d={line(path, cam, 0, t)} fill="none" stroke="var(--c)" strokeWidth="2.5" strokeLinejoin="round" />
				{quiet && (
					<path
						d={line(path, cam, quiet[0], Math.min(quiet[1], t))}
						fill="none"
						stroke="var(--fg)"
						strokeWidth="6"
						strokeLinecap="round"
						opacity="0.35"
					/>
				)}

				{Array.from({ length: node + 1 }, (_, k) =>
					verdict.bad[k] ? (
						<circle key={k} cx={cam.x(flight.y[k])} cy={cam.y(flight.x[k])} r="6" fill="var(--red)" stroke="var(--bg0h)" strokeWidth="2" />
					) : (
						<circle key={k} cx={cam.x(flight.y[k])} cy={cam.y(flight.x[k])} r="2.2" fill="var(--c)" />
					),
				)}

				<Station x={cam.x(0)} y={cam.y(0)} s={1} />
				<g transform={`translate(${cam.x(ship.y)} ${cam.y(ship.x)})`}>
					{burning && (
						<line
							x1={-push[1] * 7}
							y1={push[0] * 7}
							x2={-push[1] * (7 + plume)}
							y2={push[0] * (7 + plume)}
							stroke="var(--fg)"
							strokeWidth="4"
							strokeLinecap="round"
							opacity="0.9"
						/>
					)}
					<path d="M11,0 L-6,-7 L-3,0 L-6,7 Z" transform={`rotate(${heading})`} fill="var(--c)" stroke="var(--bg0h)" strokeWidth="2" />
				</g>

				<g transform={`translate(${width - 14 - bar} ${height - 16})`}>
					<path d={`M0,-5 V0 H${bar} V-5`} fill="none" stroke="var(--fg2)" strokeWidth="1" />
					<text x={bar / 2} y="-8" textAnchor="middle" fontSize="14" fill="var(--fg2)">
						20 m
					</text>
				</g>
				<text x="14" y={height - 14} fontSize="14" fill="var(--fg2)">
					Earth is down
				</text>
				<text x="14" y="25" fontSize="16" fontWeight="600" fill="var(--fg)">
					{clock(t)}
				</text>
				<text x="50" y="25" fontSize="14" fill="var(--fg2)">
					of 3:00 hours
				</text>
			</svg>
		</div>
	);
};

// --- what the grader reads --------------------------------------------------

interface Plot {
	title: string;
	xLabel: string;
	x: [number, number];
	y: [number, number];
	log?: boolean;
	xTicks: [number, string][];
	yTicks: [number, string][];
	/** the part of the plot the request is about */
	area?: { x?: [number, number]; y?: [number, number] };
	limit?: { at: number; from?: number; to?: number; label: string }[];
	bars?: boolean;
	point: (f: Flight, k: number) => [number, number];
	say: (f: Flight, k: number) => string;
}

const HOURS: [number, string][] = [0, 12, 24, 36].map((k) => [k, clock(k)]);

function plotFor(m: Mission): Plot {
	const cm = (v: number) => v * 100;
	if (m.kind === "slow-zone") {
		const far = Math.max(30, Math.ceil((m.radius! * 1.7) / 10) * 10);
		return {
			title: "Speed, in cm per minute",
			xLabel: "Distance from the target, in metres",
			x: [0, far],
			y: [1, 1000],
			log: true,
			xTicks: [0, 10, 20, 30].map((v) => [v, String(v)]),
			yTicks: [1, 10, 100, 1000].map((v) => [v, v === 1000 ? "1,000" : String(v)]),
			area: { x: [0, m.radius!] },
			limit: [{ at: cm(m.limit!), from: 0, to: m.radius, label: `Limit ${Math.round(cm(m.limit!))}` }],
			point: (f, k) => [f.range[k], Math.max(1, cm(f.speed[k]))],
			say: (f, k) => `${f.range[k].toFixed(1)} m away, ${cm(f.speed[k]).toFixed(0)} cm per minute`,
		};
	}
	if (m.kind === "narrow-zone")
		return {
			title: "Distance off the approach line, in metres",
			xLabel: "Distance from the target, in metres",
			x: [0, 100],
			y: [0, 40],
			xTicks: [0, 25, 50, 75, 100].map((v) => [v, String(v)]),
			yTicks: [0, 10, 20, 30, 40].map((v) => [v, String(v)]),
			area: { x: [0, m.radius!] },
			limit: [{ at: m.halfWidth!, from: 0, to: m.radius, label: `Limit ${m.halfWidth}` }],
			point: (f, k) => [f.range[k], Math.abs(f.x[k])],
			say: (f, k) => `${f.range[k].toFixed(0)} m away, ${Math.abs(f.x[k]).toFixed(1)} m off the line`,
		};
	if (m.kind === "keep-out")
		return {
			title: "Distance from the target, in metres",
			xLabel: "Time, in hours",
			x: [0, LAST],
			y: [0, 120],
			xTicks: HOURS,
			yTicks: [0, 40, 80, 120].map((v) => [v, String(v)]),
			area: { y: [0, m.radius!] },
			limit: [{ at: m.radius!, label: `Limit ${m.radius}` }],
			point: (f, k) => [k, f.range[k]],
			say: (f, k) => `${clock(k)}, ${f.range[k].toFixed(0)} m away`,
		};
	if (m.kind === "corridor")
		return {
			title: "Height above the path, in metres",
			xLabel: "Time, in hours",
			x: [0, LAST],
			y: [-24, 24],
			xTicks: HOURS,
			yTicks: [-20, 0, 20].map((v) => [v, String(v).replace("-", "−")]),
			area: { y: [-m.halfWidth!, m.halfWidth!] },
			limit: [
				{ at: m.halfWidth!, label: `Limit ${m.halfWidth}` },
				{ at: -m.halfWidth!, label: "" },
			],
			point: (f, k) => [k, f.x[k]],
			say: (f, k) => `${clock(k)}, ${Math.abs(f.x[k]).toFixed(1)} m ${f.x[k] < 0 ? "below" : "above"}`,
		};
	return {
		title: "Size of each burn, in cm per minute",
		xLabel: "Time, in hours",
		x: [-0.6, LAST + 0.6],
		y: [0, 80],
		xTicks: HOURS,
		yTicks: [0, 20, 40, 60, 80].map((v) => [v, String(v)]),
		area: m.quiet ? { x: [m.quiet[0] - 0.5, m.quiet[1] + 0.5] } : undefined,
		bars: true,
		point: (f, k) => [k, f.burn[k] > DUST ? cm(f.burn[k]) : 0],
		say: (f, k) => (f.burn[k] > DUST ? `${clock(k)}, a burn of ${cm(f.burn[k]).toFixed(0)} cm per minute` : `${clock(k)}, engine off`),
	};
}

const Graph: React.FC<{ solved: Solved; ghost: Solved | null; t: number }> = ({ solved, ghost, t }) => {
	const [ref, width] = useWidth<HTMLDivElement>(420);
	const [over, setOver] = useState<number | null>(null);
	const { mission, flight, verdict } = solved;
	const p = useMemo(() => plotFor(mission), [mission]);
	const height = 226;
	const box = { l: 44, r: width - 12, t: 14, b: height - 40 };
	const sx = (v: number) => box.l + ((v - p.x[0]) / (p.x[1] - p.x[0])) * (box.r - box.l);
	const unit = (v: number) => (p.log ? Math.log10(v / p.y[0]) / Math.log10(p.y[1] / p.y[0]) : (v - p.y[0]) / (p.y[1] - p.y[0]));
	const sy = (v: number) => box.b - Math.min(1.02, unit(v)) * (box.b - box.t);
	const flown = Math.floor(t + 1e-6);
	const at = (f: Flight, k: number) => {
		const [a, b] = p.point(f, k);
		return [sx(a), sy(b)] as const;
	};
	const curve = (f: Flight, to: number) =>
		Array.from({ length: to + 1 }, (_, k) => at(f, k)).map(([x, y], i) => `${i ? "L" : "M"}${x.toFixed(1)},${y.toFixed(1)}`).join("");

	const find = (e: React.PointerEvent<SVGSVGElement>) => {
		const r = e.currentTarget.getBoundingClientRect();
		const [mx, my] = [e.clientX - r.left, e.clientY - r.top];
		let best = -1;
		let near = 60 ** 2;
		for (let k = 0; k < NODES; k++) {
			const [x, y] = at(flight, k);
			if (x > box.r + 1) continue;
			const d = p.bars ? (x - mx) ** 2 : (x - mx) ** 2 + (y - my) ** 2;
			if (d < near) [near, best] = [d, k];
		}
		setOver(best < 0 ? null : best);
	};

	return (
		<div>
			<p className="text-[15px] text-ink1 mb-1">{p.title}</p>
			<div ref={ref} className="relative">
				<svg width={width} height={height} className="block touch-pan-y" onPointerMove={find} onPointerLeave={() => setOver(null)} aria-hidden="true">
					<defs>
						<clipPath id="plot-clip">
							<rect x={box.l} y={box.t - 8} width={box.r - box.l + 6} height={box.b - box.t + 10} />
						</clipPath>
					</defs>
					{p.area && (
						<rect
							x={p.area.x ? sx(Math.max(p.x[0], p.area.x[0])) : box.l}
							y={p.area.y ? sy(p.area.y[1]) : box.t}
							width={p.area.x ? sx(Math.min(p.x[1], p.area.x[1])) - sx(Math.max(p.x[0], p.area.x[0])) : box.r - box.l}
							height={p.area.y ? sy(p.area.y[0]) - sy(p.area.y[1]) : box.b - box.t}
							fill="var(--fg)"
							fillOpacity="0.09"
						/>
					)}
					{p.yTicks.map(([v, label]) => (
						<g key={v}>
							<line x1={box.l} x2={box.r} y1={sy(v)} y2={sy(v)} stroke="var(--bg2)" />
							<text x={box.l - 8} y={sy(v) + 5} textAnchor="end" fontSize="14" fill="var(--fg2)">
								{label}
							</text>
						</g>
					))}
					{p.xTicks.map(([v, label]) => (
						<text key={v} x={sx(v)} y={box.b + 18} textAnchor="middle" fontSize="14" fill="var(--fg2)">
							{label}
						</text>
					))}
					<text x={(box.l + box.r) / 2} y={height - 3} textAnchor="middle" fontSize="14" fill="var(--fg2)">
						{p.xLabel}
					</text>
					{p.limit?.map((l) => (
						<g key={l.at}>
							<line x1={sx(l.from ?? p.x[0])} x2={sx(l.to ?? p.x[1])} y1={sy(l.at)} y2={sy(l.at)} stroke="var(--fg2)" strokeWidth="1.5" strokeDasharray="6 4" />
							{l.label && (
								<text x={l.to ? sx(l.to / 2) : box.r - 6} y={sy(l.at) + 17} textAnchor={l.to ? "middle" : "end"} fontSize="14" fill="var(--fg)">
									{l.label}
								</text>
							)}
						</g>
					))}
					<g clipPath="url(#plot-clip)">
						{p.bars ? (
							Array.from({ length: flown + 1 }, (_, k) => {
								const [x, y] = at(flight, k);
								return flight.burn[k] > DUST ? (
									<rect key={k} x={x - 3} y={Math.min(y, box.b - 4)} width="6" height={Math.max(4, box.b - y)} rx="2" fill={verdict.bad[k] ? "var(--red)" : "var(--c)"} />
								) : null;
							})
						) : (
							<>
								{ghost && <path d={curve(ghost.flight, LAST)} fill="none" stroke="var(--fg4)" strokeWidth="1.5" strokeDasharray="3 5" />}
								<path d={curve(flight, flown)} fill="none" stroke="var(--c)" strokeWidth="2" strokeLinejoin="round" />
								{Array.from({ length: flown + 1 }, (_, k) => {
									const [x, y] = at(flight, k);
									return <circle key={k} cx={x} cy={y} r={verdict.bad[k] ? 5 : 2.6} fill={verdict.bad[k] ? "var(--red)" : "var(--c)"} stroke="var(--bg0)" strokeWidth={verdict.bad[k] ? 2 : 0} />;
								})}
							</>
						)}
					</g>
					{over !== null && <circle cx={at(flight, over)[0]} cy={at(flight, over)[1]} r="6" fill="none" stroke="var(--fg)" strokeWidth="2" />}
				</svg>
				{over !== null && (
					<Tip x={at(flight, over)[0]} y={at(flight, over)[1]} width={width}>
						{p.say(flight, over)}
					</Tip>
				)}
			</div>
			<div className="flex flex-wrap gap-x-5 gap-y-1 mt-2 min-h-[21px]">
				<Key color="var(--c)" dot={p.bars}>{ghost ? "With the rules" : "This flight"}</Key>
				{ghost && !p.bars && <Key color="var(--fg4)" dash>Before any rules</Key>}
				<Key color="var(--red)" dot>Breaks the request</Key>
			</div>
		</div>
	);
};

// --- the small ones ---------------------------------------------------------

type Outcome = "flying" | "pass" | "fail";
function outcomeOf(v: Verdict, t: number): Outcome {
	const first = v.bad.indexOf(true);
	if (first >= 0 && t >= first) return "fail";
	return t >= LAST ? (v.pass ? "pass" : "fail") : "flying";
}

const Badge: React.FC<{ outcome: Outcome }> = ({ outcome }) => {
	if (outcome === "flying") return <span className="text-[14px] text-ink4">Flying</span>;
	const pass = outcome === "pass";
	return (
		<span className="inline-flex items-center gap-1.5 text-[14px] font-semibold text-ink">
			<span className="grid place-items-center w-[18px] h-[18px] rounded-full text-onhue" style={{ background: pass ? "var(--green)" : "var(--red)" }}>
				{pass ? <Check size={13} strokeWidth={3.5} /> : <X size={13} strokeWidth={3.5} />}
			</span>
			{pass ? "Pass" : "Fail"}
		</span>
	);
};

const TILE = { w: 200, h: 92 };
const Tile: React.FC<{
	index: number;
	solved: Solved;
	t: number;
	outcome: Outcome;
	active: boolean;
	onPick: () => void;
}> = ({ index, solved, t, outcome, active, onPick }) => {
	const cam = useMemo(() => cameraFor(solved.mission, [solved.path], TILE.w, TILE.h, 10), [solved]);
	const whole = useMemo(() => line(solved.path, cam), [solved, cam]);
	const ship = positionAt(solved.path, t);
	return (
		<button
			type="button"
			onClick={onPick}
			aria-pressed={active}
			className={`text-left rounded-md p-2.5 border transition-colors ${active ? "border-[color:var(--c)] bg-bg1" : "border-bg2 bg-bg0h hover:border-bg3"}`}
		>
			<svg viewBox={`0 0 ${TILE.w} ${TILE.h}`} className="block w-full" aria-hidden="true">
				<Zones m={solved.mission} cam={cam} width={TILE.w} height={TILE.h} />
				<path d={whole} fill="none" stroke="var(--c)" strokeWidth="1.5" opacity="0.3" />
				<path d={line(solved.path, cam, 0, t)} fill="none" stroke="var(--c)" strokeWidth="2" />
				{solved.verdict.bad.map((b, k) =>
					b && k <= t ? <circle key={k} cx={cam.x(solved.flight.y[k])} cy={cam.y(solved.flight.x[k])} r="3.6" fill="var(--red)" /> : null,
				)}
				<rect x={cam.x(0) - 2.5} y={cam.y(0) - 6} width="5" height="12" fill="var(--fg)" />
				<circle cx={cam.x(ship.y)} cy={cam.y(ship.x)} r="4" fill="var(--c)" stroke="var(--bg0h)" strokeWidth="1.5" />
			</svg>
			<span className="flex flex-wrap items-center justify-between gap-x-2 mt-2">
				<span className="text-[15px] leading-tight text-ink1">
					{index + 1}. {solved.mission.short}
				</span>
				<Badge outcome={outcome} />
			</span>
		</button>
	);
};

const Rule: React.FC<{
	on: boolean;
	onToggle?: () => void;
	title: string;
	why: string;
	children: React.ReactNode;
}> = ({ on, onToggle, title, why, children }) => (
	<div className={`rounded-md border p-3.5 transition-colors ${on ? "border-[color:var(--c)]" : "border-bg3"}`}>
		<div className="flex items-start justify-between gap-4">
			<p className={`text-[17px] leading-snug font-semibold ${on ? "text-ink" : "text-ink2"}`}>{title}</p>
			{onToggle && (
				<button
					type="button"
					role="switch"
					aria-checked={on}
					aria-label={title}
					onClick={onToggle}
					className="shrink-0 w-[52px] h-[30px] rounded-full p-[3px] transition-colors"
					style={{ background: on ? "var(--c)" : "var(--bg3)" }}
				>
					<span className="block w-[24px] h-[24px] rounded-full transition-transform" style={{ background: on ? "var(--bg0)" : "var(--fg2)", transform: on ? "translateX(22px)" : "none" }} />
				</button>
			)}
		</div>
		<p className="text-[14px] leading-snug text-ink2 mt-1">{why}</p>
		{children}
	</div>
);

const Code: React.FC<{ children: string }> = ({ children }) => (
	<code className="block font-code text-[13px] leading-snug text-ink1 mt-2 min-h-[36px] break-words">{children}</code>
);

// ---------------------------------------------------------------------------

const RendezvousRulesSimulation: React.FC = () => {
	const [picked, setPicked] = useState<number | null>(null);
	const [tweaks, setTweaks] = useState<Record<string, Tweaks>>({});
	const onTick = useCallback(tick, []);
	const { state, isRunning, epoch, start, stop, reset, update } = useSimulation<State>({
		initialState: INITIAL,
		tickRate: TICK,
		onTick,
	});

	// nothing is running yet and the reader asked for less motion: show the finished flights
	const still = !isRunning && epoch === 0;
	const t = still ? LAST : state.t;

	useEffect(() => {
		if (isRunning && !state.auto && state.t >= LAST) stop();
	}, [isRunning, state.auto, state.t, stop]);

	const rules = useMemo<Rules>(
		() => ({ useSwitch: state.useSwitch, closedWindows: state.closedWindows }),
		[state.useSwitch, state.closedWindows],
	);
	const missions = useMemo(() => MISSIONS.map((m) => tweak(m, tweaks[m.id])), [tweaks]);
	const solved = useMemo(() => missions.map((m) => fly(m, rules)), [missions, rules]);
	const before = useMemo(() => missions.map((m) => fly(m, NO_RULES)), [missions]);
	const views = useMemo(() => missions.map((m, i) => [before[i].path, fly(m, ALL_RULES).path]), [missions, before]);
	const outcomes = solved.map((s) => outcomeOf(s.verdict, t));

	const shown = picked ?? (state.closedWindows && state.auto ? 3 : state.closedWindows && !state.useSwitch ? 3 : 0);
	const main = solved[shown];
	const ruled = rules.useSwitch || rules.closedWindows;
	const ghost = ruled && main.flight !== before[shown].flight ? before[shown] : null;
	const passed = solved.filter((s) => s.verdict.pass).length;
	const landed = t >= LAST;
	const book = Number(rules.useSwitch) + Number(rules.closedWindows);

	const refly = (patch: Partial<State>) => {
		update({ ...patch, auto: false, t: 0, hold: 0 });
		start();
	};
	const again = () => {
		reset();
		setPicked(null);
		setTweaks({});
		start();
	};
	const turn = (key: string, value: number) => {
		const { id } = missions[shown];
		setPicked(shown);
		setTweaks((all) => ({ ...all, [id]: { ...all[id], [key]: value } }));
		// the new path is drawn whole, so the slider answers at once
		update({ auto: false, t: LAST });
	};

	const headline = landed ? `${passed} of 8 missions pass` : book === 0 ? "No rules yet" : book === 1 ? "One rule in the book" : "Two rules in the book";
	const outcome = outcomes[shown];

	return (
		<div className="p-2 sm:p-4">
			<div className="flex flex-wrap items-end justify-between gap-x-8 gap-y-3 mb-4">
				<div>
					<p className="font-heading text-[40px] sm:text-[52px] leading-[0.95] text-ink" aria-live="polite">
						{headline}
					</p>
					<p className="text-[16px] leading-snug text-ink1 mt-2 max-w-[44em]">
						Eight requests, all solved in your browser with real orbital motion. Switch a rule on or off and every flight is planned again.
					</p>
				</div>
				<div className="flex flex-wrap gap-2">
					<SchematicButton
						onClick={() => (isRunning ? stop() : landed ? refly({}) : start())}
						icon={isRunning ? Pause : Play}
						active
					>
						{isRunning ? "Pause" : landed ? "Fly again" : "Fly"}
					</SchematicButton>
					<SchematicButton onClick={again} icon={RotateCcw}>
						Start with no rules
					</SchematicButton>
				</div>
			</div>

			<div className="grid lg:grid-cols-[minmax(0,1.55fr)_minmax(0,1fr)] gap-5">
				<div className="min-w-0">
					<Space solved={main} ghost={ghost} paths={views[shown]} t={t} />
					<div className="flex flex-wrap items-start justify-between gap-x-6 gap-y-2 mt-3">
						<p className="text-[17px] leading-snug text-ink flex-1 basis-[18em]">
							<span className="text-ink2">Mission {shown + 1}. </span>
							{tweaks[main.mission.id] ? `${main.mission.short}, with your numbers.` : `“${main.mission.request}”`}
						</p>
						<p className="flex items-center gap-2.5 text-[15px] text-ink1 basis-[17em]">
							<Badge outcome={outcome} />
							{outcome !== "flying" && <span className="leading-snug">{main.verdict.note}.</span>}
						</p>
					</div>
				</div>

				<div className="min-w-0 flex flex-col gap-4">
					<Graph solved={main} ghost={ghost} t={t} />
					<div className="grid sm:grid-cols-2 gap-x-6 gap-y-3">
						{MISSIONS[shown].knobs.map((k) => {
							const value = knobValue(main.mission, k.key);
							return (
								<label key={k.key} className="block text-[15px] leading-snug text-ink2">
									{k.label} <b className="text-ink font-semibold">{k.show(value)}</b>
									<input
										type="range"
										min={k.min}
										max={k.max}
										step={k.step}
										value={value}
										onChange={(e) => turn(k.key, Number(e.target.value))}
										className="block w-full mt-1.5"
									/>
								</label>
							);
						})}
					</div>
				</div>
			</div>

			<div className="grid md:grid-cols-3 gap-3 mt-6">
				<Rule
					on={rules.useSwitch}
					onToggle={() => refly({ useSwitch: !rules.useSwitch })}
					title="1. Near the target, switch the limit on. Never offer a choice."
					why="Learned from mission 1. It also fixes 2 and 3, which nobody showed the improver."
				>
					<Code>{rules.useSwitch ? "where(range <= R, speed - limit, off)" : "minimum(R - range, speed - limit)"}</Code>
				</Rule>
				<Rule
					on={rules.closedWindows}
					onToggle={() => refly({ closedWindows: !rules.closedWindows })}
					title="2. A time window includes both of its edges."
					why="Learned from mission 4. It also fixes 5."
				>
					<Code>{rules.closedWindows ? "start <= node <= end" : "start < node < end"}</Code>
				</Rule>
				<Rule on={false} title="3. Not written yet." why="Mission 8 needs a way to count the time between burns. Nobody has written one down, so it keeps failing.">
					{null}
				</Rule>
			</div>

			<div className="grid grid-cols-2 lg:grid-cols-4 gap-3 mt-4">
				{solved.map((s, i) => (
					<Tile key={s.mission.id} index={i} solved={s} t={t} outcome={outcomes[i]} active={i === shown} onPick={() => setPicked(i)} />
				))}
			</div>

			<p className="text-[15px] leading-snug text-ink2 mt-4 max-w-[62em]">
				One dot is five minutes, sped up about {Math.round((LAST * STEP_MIN * 60) / (FLIGHT_MS / 1000) / 100) * 100} times. The flights, the solver and the checks are real. The two AIs are not here: this toy writes each requirement the way they did before and after a rule. The solver is ours, so its numbers differ from the paper’s.
			</p>
		</div>
	);
};

export default RendezvousRulesSimulation;
