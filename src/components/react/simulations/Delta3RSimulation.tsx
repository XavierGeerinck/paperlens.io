import React, { useMemo, useState } from "react";
import { RotateCcw, Gauge, Layers } from "lucide-react";
import { SchematicCard, SchematicButton, DataReadout } from "../SketchElements";

// ---------------------------------------------------------------------------
// A toy of the Delta3R write rule, not a reconstruction model.
//
// The paper (arXiv:2612.31363) keeps a fixed-size recurrent state for
// streaming 3D reconstruction and updates it with Frame-wise Delta
// Attention: all tokens in an incoming frame write jointly, with
// content-adaptive write strengths, bidirectional within the frame and
// causal across frames. Its chunkwise implementation reduces module-level
// peak memory by approximately 40% versus token-wise KDA. On SpatialBench
// Dense (119 scenes, 16 datasets) Direct Mode improves AUC@30, depth
// accuracy and point-cloud F-Score by 2.6, 9.7 and 4.6 percentage points.
//
// This toy keeps 8 illustrative scene slots with invented true values. A
// stream of frame observations revisits slots, as a camera revisiting a
// surface does. Three write rules are compared with exact arithmetic:
// additive (state += strength * observation, so revisits double-count),
// delta (state += strength * (observation - state), so revisits fuse),
// and a growing cache (memory rises with every frame, shown as a count).
// Observation values and noise are invented and labelled as such.
// ---------------------------------------------------------------------------

const SLOTS = 8;
const TRUE_VALUES = [0.8, 0.35, 0.65, 0.2, 0.9, 0.5, 0.3, 0.75]; // invented

interface Params {
	strength: number; // write strength, the content-adaptive gate in the paper
	frames: number; // stream length
	noise: number; // observation noise amplitude, invented
	mode: "delta" | "additive" | "cache";
}

interface SlotResult {
	slot: number;
	truth: number;
	stored: number;
	visits: number;
}

function simulate(p: Params): { slots: SlotResult[]; meanError: number; memoryUnits: number } {
	// Deterministic pseudo-random stream so presets are reproducible.
	let seed = 11;
	const rand = () => {
		seed = (seed * 16807) % 2147483647;
		return seed / 2147483647;
	};
	const state = new Array(SLOTS).fill(0);
	const visits = new Array(SLOTS).fill(0);
	for (let frame = 0; frame < p.frames; frame++) {
		// Each frame observes 3 slots, with revisits as the camera moves.
		for (let t = 0; t < 3; t++) {
			const slot = Math.floor(rand() * SLOTS);
			const observation = TRUE_VALUES[slot] + (rand() - 0.5) * 2 * p.noise;
			visits[slot]++;
			if (p.mode === "delta") {
				// Write the difference between observation and stored value.
				state[slot] += p.strength * (observation - state[slot]);
			} else if (p.mode === "additive") {
				// Stack the observation on top. Revisits double-count.
				state[slot] += p.strength * observation;
			} else {
				// Growing cache: keep the latest observation per slot for
				// display, but memory grows with every frame observed.
				state[slot] = observation;
			}
		}
	}
	const slots = TRUE_VALUES.map((truth, slot) => ({
		slot,
		truth,
		stored: state[slot],
		visits: visits[slot],
	}));
	const meanError =
		slots.reduce((sum, s) => sum + Math.abs(s.stored - s.truth), 0) / SLOTS;
	// Memory in illustrative units: fixed state stays at SLOTS however long
	// the stream runs. The cache keeps 3 token records per frame.
	const memoryUnits = p.mode === "cache" ? p.frames * 3 : SLOTS;
	return { slots, meanError, memoryUnits };
}

const PRESETS: Record<string, { label: string; params: Params; note: string }> = {
	delta: {
		label: "Delta write: revisits fuse",
		params: { strength: 0.5, frames: 60, noise: 0.08, mode: "delta" },
		note: "Each observation writes only its difference from what the slot already holds, scaled by the write strength. Revisiting a surface corrects the stored value toward the truth instead of stacking a second copy on top. State size never changes, however long the stream runs.",
	},
	additive: {
		label: "Additive write: revisits stack",
		params: { strength: 0.5, frames: 60, noise: 0.08, mode: "additive" },
		note: "The default the delta rule replaces. Every observation adds its full value, so a slot seen five times holds roughly five observations worth of magnitude. The stored values blow past the truth, and the error is worst exactly where the camera looked most.",
	},
	cache: {
		label: "Growing cache: memory rises",
		params: { strength: 0.5, frames: 60, noise: 0.08, mode: "cache" },
		note: "Keep everything and the latest observation is always available, but memory grows with every frame. A stream has no natural end, so this fails the bounded-memory contract by construction, whatever it does for accuracy.",
	},
	weak: {
		label: "Write strength too weak",
		params: { strength: 0.05, frames: 60, noise: 0.08, mode: "delta" },
		note: "The boundary. A delta write with a tiny strength barely corrects anything, so early errors and empty slots persist. In Delta3R the strength is content-adaptive and learned, which is where the failure modes will hide.",
	},
};

const W = 680;
const H = 340;

const Delta3RSimulation: React.FC = () => {
	const [params, setParams] = useState<Params>(PRESETS.delta.params);
	const [activePreset, setActivePreset] = useState<string>("delta");
	const result = useMemo(() => simulate(params), [params]);

	const set = <K extends keyof Params>(key: K, value: Params[K]) => {
		setParams((prev) => ({ ...prev, [key]: value }));
		setActivePreset("custom");
	};
	const applyPreset = (key: string) => {
		setParams(PRESETS[key].params);
		setActivePreset(key);
	};

	const barW = W / SLOTS;
	const maxVal = Math.max(1.2, ...result.slots.map((s) => s.stored));

	return (
		<div className="flex flex-col gap-4">
			<SchematicCard
				title="Delta3R: delta-write toy"
				status="Toy: exact write arithmetic, invented scene values, paper numbers in the entry"
			>
				<div className="flex flex-wrap gap-2 mb-4">
					{Object.entries(PRESETS).map(([key, p]) => (
						<SchematicButton
							key={key}
							onClick={() => applyPreset(key)}
							className={activePreset === key ? "border-mint-400 text-mint-400" : ""}
						>
							{p.label}
						</SchematicButton>
					))}
					<SchematicButton onClick={() => applyPreset("delta")} icon={RotateCcw}>
						Reset
					</SchematicButton>
				</div>
				<p className="text-[13px] text-ink2 leading-relaxed mb-4">
					{activePreset === "custom"
						? "Custom settings. Watch mean error against memory: the delta write is the only rule here that keeps both bounded as the stream grows."
						: PRESETS[activePreset].note}
				</p>
				<div className="grid grid-cols-2 md:grid-cols-4 gap-4 mb-4">
					<DataReadout label="Mean slot error (toy)" value={result.meanError.toFixed(3)} />
					<DataReadout label="Memory units (toy)" value={`${result.memoryUnits}`} />
					<DataReadout label="Frames streamed" value={`${params.frames}`} />
					<DataReadout label="Paper module memory" value="about -40%" />
				</div>
				<svg viewBox={`0 0 ${W} ${H}`} className="w-full rounded bg-black/40" role="img" aria-label="Stored slot values against true values for the selected write rule">
					{result.slots.map((s, i) => {
						const x = i * barW + 14;
						const w = barW - 28;
						const storedH = (Math.min(s.stored, maxVal) / maxVal) * (H - 80);
						const truthY = H - 50 - (s.truth / maxVal) * (H - 80);
						return (
							<g key={s.slot}>
								<rect
									x={x}
									y={H - 50 - storedH}
									width={w}
									height={storedH}
									fill={Math.abs(s.stored - s.truth) < 0.15 ? "#4cc764" : "#ff5c4d"}
									opacity={0.85}
								/>
								<line x1={x - 4} y1={truthY} x2={x + w + 4} y2={truthY} stroke="#ffc400" strokeWidth={2} />
								<text x={x + w / 2} y={H - 30} fill="#94a3b8" fontSize={11} fontFamily="monospace" textAnchor="middle">
									slot {s.slot}
								</text>
								<text x={x + w / 2} y={H - 14} fill="#64748b" fontSize={10} fontFamily="monospace" textAnchor="middle">
									{s.visits} visits
								</text>
							</g>
						);
					})}
					<text x={12} y={22} fill="#94a3b8" fontSize={11} fontFamily="monospace">
						Bars: stored value. Yellow ticks: invented true value. Green: close, red: drifted.
					</text>
				</svg>
				<p className="text-[11px] font-mono text-mute mt-3">
					Anchored on the abstract: fixed-size recurrent state, Frame-wise Delta Attention
					with content-adaptive write strengths, about 40% lower module-level peak memory than
					token-wise KDA, SpatialBench Dense 119 scenes from 16 datasets, AUC@30 +2.6, depth
					accuracy +9.7, point-cloud F-Score +4.6 percentage points. Slot values here are
					illustrative.
				</p>
			</SchematicCard>

			<SchematicCard title="Controls" status="Drag a slider instead of trusting a figure">
				<div className="grid md:grid-cols-2 gap-x-6 gap-y-4">
					<label className="flex flex-col gap-1.5">
						<span className="text-[11px] font-mono text-mute flex items-center gap-1.5">
							<Gauge size={12} /> Write strength:{" "}
							<span className="text-ink1">{params.strength.toFixed(2)}</span>
						</span>
						<input
							type="range" min={0.02} max={1} step={0.02} value={params.strength}
							onChange={(e) => set("strength", Number(e.target.value))}
							className="w-full accent-emerald-400"
						/>
					</label>
					<label className="flex flex-col gap-1.5">
						<span className="text-[11px] font-mono text-mute flex items-center gap-1.5">
							<Layers size={12} /> Stream length (frames):{" "}
							<span className="text-ink1">{params.frames}</span>
						</span>
						<input
							type="range" min={5} max={300} step={5} value={params.frames}
							onChange={(e) => set("frames", Number(e.target.value))}
							className="w-full accent-emerald-400"
						/>
					</label>
					<label className="flex flex-col gap-1.5">
						<span className="text-[11px] font-mono text-mute flex items-center gap-1.5">
							<Gauge size={12} /> Observation noise:{" "}
							<span className="text-ink1">{params.noise.toFixed(2)}</span>
						</span>
						<input
							type="range" min={0} max={0.3} step={0.01} value={params.noise}
							onChange={(e) => set("noise", Number(e.target.value))}
							className="w-full accent-emerald-400"
						/>
					</label>
				</div>
				<div className="flex flex-wrap gap-2 mt-4">
					<SchematicButton
						onClick={() => set("mode", "delta")}
						className={params.mode === "delta" ? "border-mint-400 text-mint-400" : ""}
					>
						Delta write
					</SchematicButton>
					<SchematicButton
						onClick={() => set("mode", "additive")}
						className={params.mode === "additive" ? "border-mint-400 text-mint-400" : ""}
					>
						Additive write
					</SchematicButton>
					<SchematicButton
						onClick={() => set("mode", "cache")}
						className={params.mode === "cache" ? "border-mint-400 text-mint-400" : ""}
					>
						Growing cache
					</SchematicButton>
				</div>
				<p className="text-[11px] font-mono text-mute mt-4">
					What to try: stretch the stream to 300 frames in cache mode and watch memory, then
					switch to the delta write at the same length. Then drop the write strength toward
					zero and watch correction stall. Bounded memory is only useful if the write still
					corrects.
				</p>
			</SchematicCard>
		</div>
	);
};

export default Delta3RSimulation;
