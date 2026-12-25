import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { Pause, Play, Shuffle } from "lucide-react";
import { useSimulation } from "../../../hooks/useSimulation";
import { Pill, useWidth } from "../figures/parts";
import { SchematicButton } from "../SketchElements";
import { FIRST_STEP, LANDSCAPES, type Landscape, type LandscapeId, TRIES, type Try, average, height, search } from "./NestedLoops";

// ---------------------------------------------------------------------------
// One search, wrapped in zero, one or two loops that rewrite the loop below.
//
// The three searches on screen are single runs from one seed. The chart is the
// average of RUNS runs, because a single run of anything random proves nothing.
// The map, the rules and the scores are invented; the point is the structure.
// The paper's own numbers are in the entry.
// ---------------------------------------------------------------------------

const RUNS = 400;
const TICK = 70;

type Depth = 1 | 2 | 3;
const DEPTHS: { depth: Depth; name: string; does: string; color: string; dash?: string }[] = [
	{ depth: 1, name: "One loop", does: "Changes the answer", color: "var(--aqua)", dash: "7 4" },
	{ depth: 2, name: "Two loops", does: "Also changes the method", color: "var(--orange)" },
	{ depth: 3, name: "Three loops", does: "Also changes the rule for changing the method", color: "var(--c)" },
];

const CAUTIOUS = 0.5;
const BOLD = 2;

/** the site's neutral ground, from --bg0h up to a pale peak, in bands so the height reads as a map */
const BANDS = [
	[13, 12, 10],
	[25, 24, 21],
	[37, 36, 32],
	[50, 48, 44],
	[64, 62, 56],
	[80, 77, 70],
	[98, 95, 87],
	[118, 114, 105],
];

function drawMap(canvas: HTMLCanvasElement, map: Landscape) {
	const size = 280;
	canvas.width = size;
	canvas.height = size;
	const ctx = canvas.getContext("2d")!;
	const img = ctx.createImageData(size, size);
	for (let j = 0; j < size; j++)
		for (let i = 0; i < size; i++) {
			const h = height(map, i / size, 1 - j / size);
			const band = BANDS[Math.min(BANDS.length - 1, Math.floor((h / 100.01) * BANDS.length))];
			const at = (j * size + i) * 4;
			img.data[at] = band[0];
			img.data[at + 1] = band[1];
			img.data[at + 2] = band[2];
			img.data[at + 3] = 255;
		}
	ctx.putImageData(img, 0, 0);
}

/** nested rings: each one turns when its loop acts */
const Rings: React.FC<{ depth: Depth; turns: [number, number, number]; color: string }> = ({ depth, turns, color }) => (
	<svg width="58" height="58" viewBox="-29 -29 58 58" aria-hidden="true" className="shrink-0">
		{[8, 16.5, 25].map((r, i) => {
			const here = i < depth;
			const girth = 2 * Math.PI * r;
			return (
				<g key={r} style={{ transform: `rotate(${turns[i]}deg)`, transition: "transform 0.35s cubic-bezier(.3,.8,.3,1)" }}>
					<circle
						r={r}
						fill="none"
						stroke={here ? color : "var(--bg2)"}
						strokeWidth={here ? 3.5 : 1.5}
						strokeDasharray={here ? `${girth * 0.8} ${girth * 0.2}` : undefined}
						strokeLinecap="round"
					/>
				</g>
			);
		})}
	</svg>
);

const percent = (step: number) => `${Math.max(1, Math.round(step * 100))}%`;

const Search: React.FC<{ map: Landscape; run: Try[]; at: number; spec: (typeof DEPTHS)[number] }> = ({ map, run, at, spec }) => {
	const canvas = useRef<HTMLCanvasElement>(null);
	useEffect(() => {
		if (canvas.current) drawMap(canvas.current, map);
	}, [map]);

	const now = run[Math.max(0, at - 1)];
	const done = run.slice(0, at);
	const methods = done.filter((t) => t.revisedMethod).length;
	const rules = done.filter((t) => t.revisedRule).length;
	const lastChange = [...done].reverse().find((t) => t.revisedMethod);
	const since = lastChange ? at - run.indexOf(lastChange) : Infinity;

	const trail = useMemo(() => {
		const stops: [number, number][] = [map.start];
		for (const t of run.slice(0, at)) if (t.record) stops.push([t.bx, t.by]);
		return stops.map(([x, y], i) => `${i ? "L" : "M"}${(x * 100).toFixed(2)},${((1 - y) * 100).toFixed(2)}`).join("");
	}, [run, at, map]);

	const [bx, by] = at ? [now.bx, now.by] : map.start;
	const best = at ? now.best : height(map, ...map.start);
	const step = at ? now.step : FIRST_STEP;

	let said = "Same method on every try.";
	if (spec.depth > 1) {
		if (!lastChange) said = "Not stuck yet.";
		else if (lastChange.revisedRule)
			said = `Loop 3 turned the rule around: now ${lastChange.rule > 1 ? "bigger" : "smaller"} steps when stuck.`;
		else said = `Stuck, so loop 2 made the steps ${lastChange.rule > 1 ? "bigger" : "smaller"}.`;
	}

	return (
		<div className="min-w-0 grid grid-cols-[132px_minmax(0,1fr)] sm:block gap-x-4 items-center">
			<div className="col-start-2 flex items-center gap-3 mb-2 sm:mb-3 sm:min-h-[66px]">
				<Rings depth={spec.depth} turns={[at * 40, methods * 90, rules * 180]} color={spec.color} />
				<div>
					<p className="text-[19px] leading-tight font-semibold text-ink">{spec.name}</p>
					<p className="text-[15px] leading-snug text-ink2">{spec.does}</p>
				</div>
			</div>
			<div className="relative rounded-md overflow-hidden aspect-square max-w-[420px] col-start-1 row-start-1 row-span-2">
				<canvas ref={canvas} className="absolute inset-0 w-full h-full" />
				<svg viewBox="0 0 100 100" className="absolute inset-0 w-full h-full" role="img" aria-label={`${spec.name}: record ${best.toFixed(0)} of 100 after ${at} tries.`}>
					{done.map((t, i) => (
						<circle key={i} cx={t.x * 100} cy={(1 - t.y) * 100} r="0.75" fill="var(--fg)" opacity={i > at - 12 ? 0.85 : 0.32} />
					))}
					<path d={trail} fill="none" stroke={spec.color} strokeWidth="1.1" strokeLinejoin="round" />
					{/* two thirds of tries in each direction land within one step */}
					<circle cx={bx * 100} cy={(1 - by) * 100} r={step * 100} fill={spec.color} fillOpacity="0.1" stroke={spec.color} strokeWidth={since < 5 ? 1.4 : 0.6} />
					<circle cx={bx * 100} cy={(1 - by) * 100} r="2" fill={spec.color} stroke="var(--bg0)" strokeWidth="0.8" />
				</svg>
			</div>
			<div className="col-start-2">
				<div className="flex items-baseline justify-between gap-3 sm:mt-3">
					<p className="font-heading text-[44px] leading-none text-ink tabular-nums">{best.toFixed(0)}</p>
					<p className="text-[15px] text-ink2 text-right">
						Step <b className="text-ink font-semibold">{percent(step)}</b>
						<span className="hidden sm:inline"> of the map</span>
					</p>
				</div>
				<p className="text-[15px] leading-snug text-ink1 mt-1.5 min-h-[63px] sm:min-h-[42px]">{said}</p>
			</div>
		</div>
	);
};

const Averages: React.FC<{ curves: number[][]; at: number }> = ({ curves, at }) => {
	const [ref, width] = useWidth<HTMLDivElement>(900);
	const [over, setOver] = useState<number | null>(null);
	const wide = width > 620;
	const h = 270;
	const box = { l: 40, r: width - (wide ? 150 : 12), t: 14, b: h - 42 };
	const sx = (i: number) => box.l + (i / TRIES) * (box.r - box.l);
	const sy = (v: number) => box.b - (v / 100) * (box.b - box.t);
	const read = over ?? TRIES;

	// labels at the line ends, pushed apart when the lines finish together
	const ends = curves.map((c, i) => ({ i, y: sy(c[TRIES - 1]) })).sort((a, b) => a.y - b.y);
	for (let k = 1; k < ends.length; k++) ends[k].y = Math.max(ends[k].y, ends[k - 1].y + 20);

	return (
		<div>
			<p className="text-[17px] font-semibold text-ink">Average of {RUNS} searches at each depth</p>
			<p className="text-[15px] leading-snug text-ink2 mb-2">Best height found so far, out of 100. Every depth gets the same {TRIES} tries.</p>
			<div ref={ref}>
				<svg
					width={width}
					height={h}
					className="block touch-pan-y"
					onPointerMove={(e) => {
						const x = e.clientX - e.currentTarget.getBoundingClientRect().left;
						setOver(Math.min(TRIES, Math.max(1, Math.round(((x - box.l) / (box.r - box.l)) * TRIES))));
					}}
					onPointerLeave={() => setOver(null)}
					role="img"
					aria-label={`After ${TRIES} tries: ${curves.map((c, i) => `${DEPTHS[i].name} ${c[TRIES - 1].toFixed(0)}`).join(", ")}.`}
				>
					{[0, 25, 50, 75, 100].map((v) => (
						<g key={v}>
							<line x1={box.l} x2={box.r} y1={sy(v)} y2={sy(v)} stroke="var(--bg2)" />
							<text x={box.l - 8} y={sy(v) + 5} textAnchor="end" fontSize="14" fill="var(--fg2)">
								{v}
							</text>
						</g>
					))}
					{[0, 50, 100, 150].map((v) => (
						<text key={v} x={sx(v)} y={box.b + 20} textAnchor="middle" fontSize="14" fill="var(--fg2)">
							{v}
						</text>
					))}
					<text x={(box.l + box.r) / 2} y={h - 3} textAnchor="middle" fontSize="14" fill="var(--fg2)">
						Tries
					</text>
					<line x1={sx(over ?? at)} x2={sx(over ?? at)} y1={box.t} y2={box.b} stroke={over ? "var(--fg)" : "var(--bg3)"} />
					{curves.map((c, i) => (
						<path
							key={DEPTHS[i].name}
							d={c.map((v, k) => `${k ? "L" : "M"}${sx(k + 1).toFixed(1)},${sy(v).toFixed(1)}`).join("")}
							fill="none"
							stroke={DEPTHS[i].color}
							strokeWidth="2.5"
							strokeDasharray={DEPTHS[i].dash}
							strokeLinejoin="round"
						/>
					))}
					{over && curves.map((c, i) => <circle key={DEPTHS[i].name} cx={sx(over)} cy={sy(c[over - 1])} r="5" fill={DEPTHS[i].color} stroke="var(--bg0)" strokeWidth="2" />)}
					{wide &&
						ends.map(({ i, y }) => (
							<g key={i}>
								<line x1={box.r + 3} y1={sy(curves[i][TRIES - 1])} x2={box.r + 14} y2={y} stroke="var(--bg3)" />
								<text x={box.r + 19} y={y + 5} fontSize="15" fill="var(--fg)">
									{DEPTHS[i].name}
								</text>
							</g>
						))}
				</svg>
			</div>
			<div className="flex flex-wrap gap-x-7 gap-y-1 mt-2">
				{curves.map((c, i) => (
					<span key={DEPTHS[i].name} className="inline-flex items-center gap-2 text-[15px] text-ink2">
						<svg width="22" height="8" aria-hidden="true">
							<line x1="0" x2="22" y1="4" y2="4" stroke={DEPTHS[i].color} strokeWidth="3" strokeDasharray={DEPTHS[i].dash} />
						</svg>
						{DEPTHS[i].name} <b className="text-ink font-semibold">{c[read - 1].toFixed(0)}</b>
					</span>
				))}
				<span className="text-[15px] text-ink4">after {read} tries</span>
			</div>
		</div>
	);
};

/** what the averages say, in words, so the reader is not left to guess which gap matters */
function reading(map: LandscapeId, [one, two, three]: number[]) {
	const gain = Math.round(three - two);
	if (map === "smooth") {
		const lost = Math.round(one - Math.min(two, three));
		return lost < 2
			? "One loop already finds the top. The extra loops have nothing to add."
			: `One loop already finds the top. Stepping in too early costs the deeper searches up to ${lost} points.`;
	}
	if (gain >= 3) return `The second loop has the wrong instinct, and no way to notice. The third loop notices, and that is worth ${gain} points.`;
	if (gain <= -3) return `The second loop was right from the start. The third loop still questions it, and that costs ${-gain} points.`;
	return "Here the third loop makes almost no difference.";
}

interface State extends Record<string, unknown> {
	at: number;
}
const INITIAL: State = { at: 0 };

const NestedLoopsSimulation: React.FC = () => {
	const [id, setId] = useState<LandscapeId>("islands");
	const [instinct, setInstinct] = useState(CAUTIOUS);
	const [patience, setPatience] = useState(4);
	const [seed, setSeed] = useState(67);
	const map = LANDSCAPES[id];

	const onTick = useCallback((s: State) => ({ at: Math.min(TRIES, s.at + 1) }), []);
	const { state, isRunning, epoch, start, stop, update } = useSimulation<State>({ initialState: INITIAL, tickRate: TICK, onTick });
	const still = !isRunning && epoch === 0;
	const at = still ? TRIES : state.at;

	useEffect(() => {
		if (isRunning && state.at >= TRIES) stop();
	}, [isRunning, state.at, stop]);

	const runs = useMemo(() => DEPTHS.map(({ depth }) => search(map, { depth, instinct, patience }, seed)), [map, instinct, patience, seed]);
	const curves = useMemo(() => DEPTHS.map(({ depth }) => average(map, { depth, instinct, patience }, RUNS)), [map, instinct, patience]);

	const replay = () => {
		update({ at: 0 });
		start();
	};
	const change = (apply: () => void) => {
		apply();
		replay();
	};

	return (
		<div className="p-2 sm:p-4">
			<div className="flex flex-wrap items-end gap-x-10 gap-y-4 mb-6">
				<fieldset className="min-w-0">
					<legend className="text-[15px] text-ink2 mb-2">The map they search</legend>
					<div className="flex flex-wrap gap-2">
						{(["islands", "smooth"] as const).map((k) => (
							<Pill key={k} on={id === k} onClick={() => change(() => setId(k))}>
								{LANDSCAPES[k].label}
							</Pill>
						))}
					</div>
				</fieldset>
				<fieldset className="min-w-0">
					<legend className="text-[15px] text-ink2 mb-2">When stuck, loop 2 first tries</legend>
					<div className="flex flex-wrap gap-2">
						<Pill on={instinct === CAUTIOUS} onClick={() => change(() => setInstinct(CAUTIOUS))}>
							Smaller steps
						</Pill>
						<Pill on={instinct === BOLD} onClick={() => change(() => setInstinct(BOLD))}>
							Bigger steps
						</Pill>
					</div>
				</fieldset>
				<label className="block text-[15px] text-ink2 basis-[250px] flex-1 max-w-[310px]">
					Stuck means <b className="text-ink font-semibold">{patience} tries</b> without a record
					<input type="range" min={2} max={12} step={1} value={patience} onChange={(e) => setPatience(Number(e.target.value))} className="block w-full mt-3 mb-2" />
				</label>
				<div className="flex flex-wrap gap-2 lg:ml-auto">
					<SchematicButton onClick={() => (isRunning ? stop() : at >= TRIES ? replay() : start())} icon={isRunning ? Pause : Play} active>
						{isRunning ? "Pause" : at >= TRIES ? "Run again" : "Run"}
					</SchematicButton>
					<SchematicButton onClick={() => change(() => setSeed((s) => s + 1))} icon={Shuffle}>
						New luck
					</SchematicButton>
				</div>
			</div>

			<div className="grid sm:grid-cols-3 gap-x-5 gap-y-5">
				{DEPTHS.map((spec, i) => (
					<Search key={spec.depth} map={map} run={runs[i]} at={at} spec={spec} />
				))}
			</div>

			<div className="mt-7 pt-6 border-t border-bg2">
				<p className="text-[20px] leading-snug text-ink mb-5 max-w-[46em]" aria-live="polite">
					{reading(id, curves.map((c) => c[TRIES - 1]))}
				</p>
				<Averages curves={curves} at={at} />
			</div>

			<p className="text-[15px] leading-snug text-ink2 mt-5 max-w-[62em]">
				Lighter ground is higher. The ring shows how far the search steps. The upper loops never see the map, only whether the record moved. This is a toy of the structure, not of Multivac-RSI: the maps and rules are invented, and an upper loop costs nothing here, while in the paper it costs tokens.
			</p>
		</div>
	);
};

export default NestedLoopsSimulation;
