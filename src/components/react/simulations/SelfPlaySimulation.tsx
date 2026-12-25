import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { Pause, Play, Shuffle } from "lucide-react";
import { useSimulation } from "../../../hooks/useSimulation";
import { Pill, useWidth } from "../figures/parts";
import { SchematicButton } from "../SketchElements";
import { FULL_CIRCLE, type Method, type Player, type Run, VERSIONS, play } from "./SelfPlay";

// ---------------------------------------------------------------------------
// One player, trained three ways, on a game that can be pure skill, pure
// rock-paper-scissors, or anything between.
//
// Height is skill. The angle round the tower is style, and how far out a version
// stands is how strongly it commits to that style. Every position is worked out
// by the model in SelfPlay.ts, never drawn by hand. The game is invented; the
// paper's own numbers are in the entry.
// ---------------------------------------------------------------------------

const TICK = 50;
const PER_TICK = 0.4;
const LAST = VERSIONS - 1;
const TOP_SKILL = 26;
/** the tilt of the camera when it looks from the side, in radians */
const SIDE = 0.3;

const METHODS: { id: Method; name: string; does: string; color: string }[] = [
	{ id: "self", name: "Only itself", does: "Always plays its newest version", color: "var(--orange)" },
	{ id: "past", name: "Its whole past", does: "Plays every old version equally often", color: "var(--aqua)" },
	{ id: "league", name: "A league", does: "Plays itself, old versions it struggles with, and exploiters", color: "var(--c)" },
];

/** clockwise round the tower each style beats the one before it */
const STYLES = [
	{ name: "Rock", at: Math.PI / 2 },
	{ name: "Paper", at: -Math.PI / 6 },
	{ name: "Scissors", at: (-5 * Math.PI) / 6 },
];

const mid = (a: Player, b: Player, t: number): Player => ({
	skill: a.skill + (b.skill - a.skill) * t,
	x: a.x + (b.x - a.x) * t,
	y: a.y + (b.y - a.y) * t,
});

interface TowerProps {
	run: Run;
	at: number;
	yaw: number;
	/** 0 looks from the side, 1 straight down */
	above: number;
	width: number;
	color: string;
	name: string;
	losesTo: number;
}

const Tower: React.FC<TowerProps> = ({ run, at, yaw, above, width, color, name, losesTo }) => {
	const small = width < 200;
	const height = small ? 236 : Math.min(390, width * 1.2);
	const pitch = SIDE + above * (Math.PI / 2 - SIDE);
	const radius = width * (small ? 0.36 : 0.34);
	const lift = Math.cos(pitch);
	const flat = Math.sin(pitch);
	const room = small ? 24 : 30;
	// the highest ring just fits under the top edge when seen from the side
	const tall = ((height - room - 6 - radius * 2 * Math.sin(SIDE)) / Math.cos(SIDE)) * (TOP_SKILL / 25);
	const cx = width / 2;
	// the foot of the tower slides to the middle of the frame as the camera climbs
	const foot = (height - radius * Math.sin(SIDE) - room) * (1 - above) + (height / 2) * above;

	const project = (p: Player) => {
		const c = Math.cos(yaw);
		const s = Math.sin(yaw);
		const across = p.x * c - p.y * s;
		const away = p.x * s + p.y * c;
		return { x: cx + across * radius, y: foot - away * radius * flat - (p.skill / TOP_SKILL) * tall * lift, near: -away };
	};
	const ring = (skill: number) => {
		const o = project({ skill, x: 0, y: 0 });
		return { cx: o.x, cy: o.y, rx: radius, ry: radius * flat };
	};

	const whole = Math.floor(at);
	const head = whole >= LAST ? run.versions[LAST] : mid(run.versions[whole], run.versions[whole + 1], at - whole);
	const trail = [...run.versions.slice(0, whole + 1), head];
	const points = trail.map(project);
	const now = points[points.length - 1];
	const rival = losesTo >= 0 ? project(run.versions[losesTo]) : null;

	return (
		<svg width={width} height={height} className="block" role="img" aria-label={`${name}: version ${whole + 1}, skill ${head.skill.toFixed(0)}.`}>
			{[0, 5, 10, 15, 20, 25].map((s) => (
				<ellipse key={s} {...ring(s)} fill={s ? "none" : "var(--bg0h)"} stroke="var(--bg3)" strokeWidth={s ? 1 : 1.5} opacity={s ? (above > 0.5 ? 0 : 0.75) : 1} />
			))}
			<line x1={cx} x2={cx} y1={project({ skill: 0, x: 0, y: 0 }).y} y2={project({ skill: 25, x: 0, y: 0 }).y} stroke="var(--bg3)" strokeDasharray="2 5" />
			{STYLES.map((s) => {
				const p = project({ skill: 0, x: Math.cos(s.at) * 1.2, y: Math.sin(s.at) * 1.2 });
				const half = s.name.length * (small ? 3.1 : 3.7);
				const x = Math.min(width - half, Math.max(half, p.x + ((p.x - cx) / radius) * half * 0.6));
				return (
					<text key={s.name} x={x} y={p.y + 5} textAnchor="middle" fontSize={small ? 12 : 14} fill="var(--fg2)" opacity={p.near > -0.2 || above > 0.4 ? 1 : 0.35}>
						{s.name}
					</text>
				);
			})}
			{run.exploiters.slice(0, whole).map((e, i) => {
				const p = project(e);
				return <circle key={i} cx={p.x} cy={p.y} r={small ? 2 : 2.6} fill="none" stroke="var(--fg2)" strokeWidth="1.2" opacity={i > whole - 6 ? 0.9 : 0.4} />;
			})}
			{points.slice(1).map((p, i) => (
				<line
					key={i}
					x1={points[i].x}
					y1={points[i].y}
					x2={p.x}
					y2={p.y}
					stroke={color}
					strokeWidth={2 + (p.near + 1) * 0.9}
					strokeLinecap="round"
					opacity={0.42 + (p.near + 1) * 0.29}
				/>
			))}
			{points.slice(0, -1).map((p, i) => (
				<circle key={i} cx={p.x} cy={p.y} r={small ? 2 : 2.8} fill={color} opacity={0.5 + (p.near + 1) * 0.25} />
			))}
			{rival && (
				<g>
					<line x1={now.x} y1={now.y} x2={rival.x} y2={rival.y} stroke="var(--red)" strokeWidth="2" strokeDasharray="5 4" />
					<circle cx={rival.x} cy={rival.y} r={small ? 5 : 7} fill="none" stroke="var(--red)" strokeWidth="2.5" />
				</g>
			)}
			<circle cx={now.x} cy={now.y} r={small ? 6 : 8} fill={color} stroke="var(--bg0)" strokeWidth="2.5" />
		</svg>
	);
};

/** a win rate on a short track, with the coin-flip line marked */
const Rate: React.FC<{ label: string; value: number; color: string; bad: number }> = ({ label, value, color, bad }) => {
	const losing = value < bad;
	return (
		<div className="mt-2.5">
			<p className="flex items-baseline justify-between gap-2 text-[15px] leading-tight text-ink2">
				<span>{label}</span>
				<b className="text-ink font-semibold tabular-nums">{Math.round(value * 100)}%</b>
			</p>
			<div className="relative h-[7px] mt-1.5 rounded-full bg-bg2">
				<div className="absolute inset-y-0 left-0 rounded-full" style={{ width: `${Math.max(1.5, value * 100)}%`, background: losing ? "var(--red)" : color }} />
				<div className="absolute -inset-y-[3px] w-[2px] bg-ink2" style={{ left: "calc(50% - 1px)" }} />
			</div>
		</div>
	);
};

/** what these towers show, in words, worked out from the numbers on screen */
function reading(pct: number, runs: Run[]) {
	const [self, , league] = runs;
	const end = (r: Run) => r.versions[LAST].skill;
	const lost = self.worst[LAST];
	if (lost.rate < 0.495) return `Playing only itself goes in circles. Its version ${VERSIONS} loses to its own version ${lost.by + 1}.`;
	if (pct === 0) return "No style has a counter here, so playing only itself is the fastest way up. The past is a waste of time.";
	if (self.counter[LAST] < 0.3 && end(self) > end(league) - 3)
		return `Playing only itself looks perfect from the inside: it beats every old version. Yet the right counter-style would beat it ${Math.round((1 - self.counter[LAST]) * 100)}% of the time.`;
	if (self.counter[LAST] < 0.3) return `Playing only itself still beats all its old versions, but it has fallen behind, and the right counter-style beats it ${Math.round((1 - self.counter[LAST]) * 100)}% of the time.`;
	return "A little rock-paper-scissors does no harm yet. Playing only itself is still the fastest way up.";
}

interface State extends Record<string, unknown> {
	at: number;
	yaw: number;
}
const INITIAL: State = { at: 0, yaw: -0.5 };
const STILL: State = { at: LAST, yaw: 0.35 };

const SelfPlaySimulation: React.FC = () => {
	const [pct, setPct] = useState(90);
	const [seed, setSeed] = useState(4);
	const [exploiters, setExploiters] = useState(true);
	const [overhead, setOverhead] = useState(false);
	const [above, setAbove] = useState(0);
	const [ref, width] = useWidth<HTMLDivElement>(1000);
	const drag = useRef<{ x: number; yaw: number } | null>(null);

	const onTick = useCallback((s: State) => ({ at: Math.min(LAST, s.at + PER_TICK), yaw: drag.current ? s.yaw : s.yaw + 0.012 }), []);
	const { state, isRunning, epoch, start, stop, update } = useSimulation<State>({ initialState: INITIAL, tickRate: TICK, onTick });
	const still = !isRunning && epoch === 0 && state.yaw === INITIAL.yaw;
	const { at, yaw } = still ? STILL : state;

	useEffect(() => {
		if (isRunning && state.at >= LAST) stop();
	}, [isRunning, state.at, stop]);

	// the camera climbs instead of cutting, so a spiral is seen to turn into a circle
	useEffect(() => {
		const goal = overhead ? 1 : 0;
		if (matchMedia("(prefers-reduced-motion: reduce)").matches) return setAbove(goal);
		let frame = 0;
		const move = () =>
			setAbove((a) => {
				if (Math.abs(goal - a) < 0.004) return goal;
				frame = requestAnimationFrame(move);
				return a + (goal - a) * 0.13;
			});
		frame = requestAnimationFrame(move);
		return () => cancelAnimationFrame(frame);
	}, [overhead]);

	const circle = (pct / 100) * FULL_CIRCLE;
	const runs = useMemo(() => METHODS.map((m) => play(m.id, circle, seed, exploiters)), [circle, seed, exploiters]);

	const replay = () => {
		update({ at: 0 });
		start();
	};
	const done = at >= LAST;
	const narrow = width < 640;
	const towerWidth = narrow ? Math.min(168, width * 0.46) : (width - 48) / 3;
	const version = Math.floor(at);

	const turn = {
		onPointerDown: (e: React.PointerEvent) => {
			drag.current = { x: e.clientX, yaw };
			e.currentTarget.setPointerCapture(e.pointerId);
		},
		onPointerMove: (e: React.PointerEvent) => {
			if (drag.current) update({ at, yaw: drag.current.yaw + (e.clientX - drag.current.x) * 0.011 });
		},
		onPointerUp: () => {
			drag.current = null;
		},
		onPointerCancel: () => {
			drag.current = null;
		},
	};

	return (
		<div className="p-2 sm:p-4">
			<div className="flex flex-wrap items-end gap-x-9 gap-y-4 mb-5">
				<label className="block text-[15px] text-ink2 basis-[280px] flex-1 max-w-[400px]">
					How much of the game is rock, paper, scissors: <b className="text-ink font-semibold">{pct}%</b>
					<input
						type="range"
						min={0}
						max={100}
						step={5}
						value={pct}
						onChange={(e) => {
							setPct(Number(e.target.value));
							stop();
							update({ at: LAST, yaw });
						}}
						className="block w-full mt-3 mb-1.5"
					/>
					<span className="flex justify-between text-[14px] text-ink4">
						<span>Only skill counts</span>
						<span>Every style has a counter</span>
					</span>
				</label>
				<fieldset className="min-w-0">
					<legend className="text-[15px] text-ink2 mb-2">Exploiters in the league</legend>
					<div className="flex gap-2">
						<Pill on={exploiters} onClick={() => setExploiters(true)}>
							Yes
						</Pill>
						<Pill on={!exploiters} onClick={() => setExploiters(false)}>
							No
						</Pill>
					</div>
				</fieldset>
				<fieldset className="min-w-0">
					<legend className="text-[15px] text-ink2 mb-2">Look from</legend>
					<div className="flex gap-2">
						<Pill on={!overhead} onClick={() => setOverhead(false)}>
							The side
						</Pill>
						<Pill on={overhead} onClick={() => setOverhead(true)}>
							Above
						</Pill>
					</div>
				</fieldset>
				<div className="flex flex-wrap gap-2 lg:ml-auto">
					<SchematicButton onClick={() => (isRunning ? stop() : done ? replay() : start())} icon={isRunning ? Pause : Play} active>
						{isRunning ? "Pause" : done ? "Run again" : "Run"}
					</SchematicButton>
					<SchematicButton
						onClick={() => {
							setSeed((s) => s + 1);
							replay();
						}}
						icon={Shuffle}
					>
						New start
					</SchematicButton>
				</div>
			</div>

			<p className="text-[20px] leading-snug text-ink mb-5 max-w-[46em] min-h-[84px] sm:min-h-[56px]" aria-live="polite">
				{reading(pct, runs)}
			</p>

			<div ref={ref} className={narrow ? "grid gap-y-6" : "grid grid-cols-3 gap-x-6"}>
				{METHODS.map((m, i) => {
					const run = runs[i];
					const worst = run.worst[version];
					return (
						<div key={m.id} className={narrow ? "grid grid-cols-[auto_minmax(0,1fr)] gap-x-4 items-center" : "min-w-0"}>
							<div className={`touch-pan-y cursor-grab active:cursor-grabbing select-none ${narrow ? "row-span-2" : "order-2"}`} {...turn}>
								<Tower run={run} at={at} yaw={yaw} above={above} width={towerWidth} color={m.color} name={m.name} losesTo={version > 0 && worst.rate < 0.495 ? worst.by : -1} />
							</div>
							<div className={narrow ? "" : "min-h-[68px]"}>
								<p className="flex items-center gap-2.5 text-[19px] leading-tight font-semibold text-ink">
									<span className="block w-3 h-3 rounded-full shrink-0" style={{ background: m.color }} />
									{m.name}
								</p>
								<p className="text-[15px] leading-snug text-ink2 mt-1">{m.id === "league" && !exploiters ? "Plays itself, and old versions it struggles with" : m.does}</p>
							</div>
							<div className={narrow ? "self-start" : ""}>
								<p className="flex items-baseline justify-between gap-2 text-[15px] text-ink2 mt-2">
									<span>Skill</span>
									<b className="font-heading font-normal text-[34px] leading-none text-ink tabular-nums">{run.versions[version].skill.toFixed(0)}</b>
								</p>
								<Rate label="Wins against its toughest past self" value={version ? worst.rate : 0.5} color={m.color} bad={0.495} />
								<Rate label="Wins against a perfect counter" value={run.counter[version]} color={m.color} bad={0.25} />
							</div>
						</div>
					);
				})}
			</div>

			<p className="text-[15px] leading-snug text-ink2 mt-6 max-w-[62em]">
				Drag a tower to turn it. Every dot is one version of the player. Higher is more skilled, the side it stands on is its style, and the middle means no fixed style. A dashed red line joins a version to the past self that beats it, and small hollow dots are exploiters. The upright mark on each bar is an even match. A perfect counter is equally skilled and has exactly the right style, so 50% is the best possible there. This is a toy with invented numbers: no Go and no StarCraft is played here.
			</p>
		</div>
	);
};

export default SelfPlaySimulation;
