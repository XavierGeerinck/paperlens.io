import React, { useMemo, useState } from "react";
import { RotateCcw, Layers, Users, Timer } from "lucide-react";
import { SchematicCard, SchematicButton, DataReadout, TechBadge } from "../SketchElements";

// ---------------------------------------------------------------------------
// A toy of the mechanism, not of the system.
//
// S tenant sessions share G GPUs. Each session has K optimizer steps, each
// step has n microbatches (samples), and a microbatch's compute time is drawn
// from Uniform[1 - spread, 1 + spread] (mean 1) with a seeded PRNG. The
// times, the distributions, and the step count are the toy's own invention,
// chosen to make the tradeoff legible.
//
// Sync mode (FSDP2-like): a global step barrier. Each step runs its n
// microbatches on n of the G GPUs and takes as long as the slowest one;
// the other G-n GPUs idle. Total time is the sum over steps of the step
// maximum. This is the barrier waste.
//
// Async mode (MintZero-like): no barrier. Any idle GPU takes the next
// ready microbatch from any session, while step order within each session
// is preserved: a session's step k+1 becomes ready only when all of its
// step-k microbatches finished. The optimizer update runs on the host CPU
// and is off the critical path, so it adds no time here. This is greedy
// list scheduling with per-session precedence, computed exactly by an
// event-driven simulation, not by sampling.
//
// Two consequences fall out of the model, and both match the paper's
// qualitative claims. With one session, async cannot beat sync at all:
// the session's own chain of dependent steps is the critical path in both
// modes, so the speedup is exactly 1.00x, as the paper measures
// (1.00x-1.06x). With fewer samples than GPUs, sync leaves most GPUs
// empty while async fills them, so the speedup grows toward G/n. The
// paper's measured numbers (up to 1.90x concurrent, up to 5.58x with
// fewer samples than GPUs, 98.2% utilization under bursty arrivals) are
// in the entry, not in this toy: the toy shows why the gain appears
// where it does, not the paper's measurements.
// ---------------------------------------------------------------------------

// CORE-START
interface Params {
	gpus: number;
	sessions: number;
	samples: number;
	spread: number;
}

const STEPS_PER_SESSION = 12;

/** Deterministic PRNG so results are stable for a given setting. */
function mulberry32(seed: number): () => number {
	let a = seed >>> 0;
	return () => {
		a |= 0;
		a = (a + 0x6d2b79f5) | 0;
		let t = Math.imul(a ^ (a >>> 15), 1 | a);
		t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
		return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
	};
}

interface SimResult {
	syncTime: number;
	asyncTime: number;
	speedup: number;
	utilSync: number;
	utilAsync: number;
	idleSync: number;
	idleAsync: number;
}

function simulate(p: Params): SimResult {
	const n = Math.min(p.samples, p.gpus);
	const seed =
		(p.gpus * 1000 + p.sessions * 100 + n * 10 + Math.round(p.spread * 100)) *
		7919;
	const rng = mulberry32(seed);

	// times[j][k][i]: microbatch times, Uniform[1 - spread, 1 + spread].
	const times: number[][][] = [];
	let totalWork = 0;
	for (let j = 0; j < p.sessions; j++) {
		const sess: number[][] = [];
		for (let k = 0; k < STEPS_PER_SESSION; k++) {
			const step: number[] = [];
			for (let i = 0; i < n; i++) {
				const t = 1 - p.spread + 2 * p.spread * rng();
				step.push(t);
				totalWork += t;
			}
			sess.push(step);
		}
		times.push(sess);
	}

	// Sync: sum over steps of the step maximum (the barrier).
	let syncTime = 0;
	for (const sess of times) {
		for (const step of sess) {
			syncTime += Math.max(...step);
		}
	}

	// Async: greedy list scheduling with per-session step precedence.
	// A session's step k+1 is released when all of step k finished.
	const ready: Array<[number, number, number]> = [];
	const nextStep: number[] = new Array(p.sessions).fill(0);
	const remainingInStep: number[] = new Array(p.sessions).fill(0);
	const releaseStep = (j: number) => {
		const k = nextStep[j];
		if (k >= STEPS_PER_SESSION) return;
		for (let i = 0; i < n; i++) ready.push([j, k, i]);
		remainingInStep[j] = n;
	};
	for (let j = 0; j < p.sessions; j++) releaseStep(j);

	// Event queue as a sorted array (small: at most a few hundred events).
	const events: Array<[number, number, number, number]> = [];
	let freeWorkers = p.gpus;
	let now = 0;
	let makespan = 0;
	while (ready.length > 0 || events.length > 0) {
		while (ready.length > 0 && freeWorkers > 0) {
			const [j, k, i] = ready.shift()!;
			const t = times[j][k][i];
			events.push([now + t, j, k, i]);
			events.sort((a, b) => a[0] - b[0]);
			freeWorkers -= 1;
		}
		if (events.length === 0) break;
		const [finish, j, ,] = events.shift()!;
		now = finish;
		makespan = Math.max(makespan, now);
		freeWorkers += 1;
		remainingInStep[j] -= 1;
		if (remainingInStep[j] === 0) {
			nextStep[j] += 1;
			releaseStep(j);
		}
	}

	const asyncTime = makespan;
	return {
		syncTime,
		asyncTime,
		speedup: syncTime / asyncTime,
		utilSync: totalWork / (p.gpus * syncTime),
		utilAsync: totalWork / (p.gpus * asyncTime),
		idleSync: p.gpus * syncTime - totalWork,
		idleAsync: p.gpus * asyncTime - totalWork,
	};
}
// CORE-END

const PRESETS: Record<string, { label: string; params: Params; note: string }> = {
	oneSession: {
		label: "One session",
		params: { gpus: 4, sessions: 1, samples: 4, spread: 0.3 },
		note: "Speedup is exactly 1.00x, at any length spread: with one session the chain of dependent steps is the critical path in both modes, so there is nothing to steal and nothing to fill. The paper measures 1.00x-1.06x of FSDP2 throughput for one session.",
	},
	concurrent: {
		label: "Four tenants, mixed lengths",
		params: { gpus: 4, sessions: 4, samples: 4, spread: 0.7 },
		note: "Speedup about 1.4x in this toy, utilization 70% to 99%: the gain is pure barrier waste, fast GPUs no longer waiting on the slowest microbatch of each step. The paper measures up to 1.90x with one sample per GPU, where real workloads add pipeline bubbles and tail effects this toy omits.",
	},
	fewSamples: {
		label: "Few samples, many GPUs",
		params: { gpus: 8, sessions: 6, samples: 1, spread: 0.5 },
		note: "Speedup about 5.5x in this toy, utilization 12% to 69%: with one sample per step, the synchronized schedule leaves seven of eight GPUs empty on every step, while the async schedule fills them from other sessions. The paper measures up to 5.58x in this regime, against plain FSDP2.",
	},
	bursty: {
		label: "Bursty arrivals",
		params: { gpus: 4, sessions: 8, samples: 2, spread: 0.8 },
		note: "Speedup about 2.5x in this toy, utilization 39% to 98%: eight sessions of uneven lengths swamp the barrier schedule, while the async schedule keeps the GPUs fed. The paper measures 1.63x-1.67x over static GPU binding and 98.2% active utilization under bursty arrivals.",
	},
};

const Bar: React.FC<{ label: string; value: number; display: string; color: string }> = ({
	label,
	value,
	display,
	color,
}) => (
	<div>
		<div className="flex items-baseline justify-between mb-1">
			<span className="text-[11px] font-mono text-mute">{label}</span>
			<span className="text-sm font-mono text-ink1 tabular-nums">{display}</span>
		</div>
		<div className="h-2 rounded bg-bg2 overflow-hidden">
			<div
				className="h-full rounded transition-all"
				style={{ width: `${Math.min(100, value * 100)}%`, background: color }}
			/>
		</div>
	</div>
);

const MintZeroSimulation: React.FC = () => {
	const [params, setParams] = useState<Params>(PRESETS.concurrent.params);
	const [activePreset, setActivePreset] = useState<string>("concurrent");
	const result = useMemo(() => simulate(params), [params]);

	const set = <K extends keyof Params>(key: K, value: Params[K]) => {
		setParams((prev) => ({ ...prev, [key]: value }));
		setActivePreset("custom");
	};

	const applyPreset = (key: string) => {
		setParams(PRESETS[key].params);
		setActivePreset(key);
	};

	return (
		<div className="flex flex-col gap-4">
			<SchematicCard title="MINTZERO // REMOVE THE BARRIER TOY" status="toy: microbatch times invented, paper numbers in the entry">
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
					<SchematicButton onClick={() => applyPreset("concurrent")} icon={RotateCcw}>
						Reset
					</SchematicButton>
				</div>

				<p className="text-[13px] text-ink2 leading-relaxed mb-4">
					{activePreset === "custom"
						? "Custom settings. The speedup is the lever: one session gains nothing, mixed lengths buy the barrier back, and few samples per GPU is where the synchronized schedule leaves GPUs empty."
						: PRESETS[activePreset].note}
				</p>

				<div className="grid grid-cols-2 md:grid-cols-4 gap-4 mb-4">
					<DataReadout label="SPEEDUP (ASYNC VS SYNC)" value={`${result.speedup.toFixed(2)}x`} />
					<DataReadout
						label="GPU UTILIZATION, SYNC"
						value={`${Math.round(result.utilSync * 100)}%`}
					/>
					<DataReadout
						label="GPU UTILIZATION, ASYNC"
						value={`${Math.round(result.utilAsync * 100)}%`}
					/>
					<DataReadout
						label="IDLE GPU-TIME REMOVED"
						value={`${Math.max(0, result.idleSync - result.idleAsync).toFixed(1)} units`}
					/>
				</div>

				<div className="flex flex-col gap-3 mb-4">
					<Bar
						label="Makespan, sync schedule (shorter is faster)"
						value={result.syncTime / Math.max(result.syncTime, result.asyncTime)}
						display={`${result.syncTime.toFixed(1)} time units`}
						color="var(--rose)"
					/>
					<Bar
						label="Makespan, async schedule"
						value={result.asyncTime / Math.max(result.syncTime, result.asyncTime)}
						display={`${result.asyncTime.toFixed(1)} time units`}
						color="var(--mint)"
					/>
					<Bar
						label="Async GPU utilization (higher is busier)"
						value={result.utilAsync}
						display={`${Math.round(result.utilAsync * 100)}% (sync: ${Math.round(result.utilSync * 100)}%)`}
						color="var(--aqua)"
					/>
				</div>

				<p className="text-[11px] font-mono text-mute">
					Sync time is the sum over steps of the slowest microbatch in the step, the
					barrier. Async time comes from an exact event-driven simulation of greedy
					list scheduling with per-session step order preserved. Idle GPU-time is
					GPU count times makespan minus total work.
				</p>
			</SchematicCard>

			<SchematicCard title="CONTROLS" status="drag a slider instead of trusting a figure">
				<div className="grid md:grid-cols-2 gap-x-6 gap-y-4">
					<label className="flex flex-col gap-1.5">
						<span className="text-[11px] font-mono text-mute flex items-center gap-1.5">
							<Layers size={12} /> GPUs:{" "}
							<span className="text-ink1">{params.gpus}</span>
						</span>
						<input
							type="range"
							min={2}
							max={8}
							step={1}
							value={params.gpus}
							onChange={(e) => set("gpus", Number(e.target.value))}
							className="w-full accent-emerald-400"
						/>
					</label>

					<label className="flex flex-col gap-1.5">
						<span className="text-[11px] font-mono text-mute flex items-center gap-1.5">
							<Users size={12} /> Concurrent tenant sessions:{" "}
							<span className="text-ink1">{params.sessions}</span>
						</span>
						<input
							type="range"
							min={1}
							max={8}
							step={1}
							value={params.sessions}
							onChange={(e) => set("sessions", Number(e.target.value))}
							className="w-full accent-emerald-400"
						/>
					</label>

					<label className="flex flex-col gap-1.5">
						<span className="text-[11px] font-mono text-mute flex items-center gap-1.5">
							<Timer size={12} /> Samples per step (per GPU):{" "}
							<span className="text-ink1">{Math.min(params.samples, params.gpus)}</span>
						</span>
						<input
							type="range"
							min={1}
							max={8}
							step={1}
							value={params.samples}
							onChange={(e) => set("samples", Number(e.target.value))}
							className="w-full accent-emerald-400"
						/>
					</label>

					<label className="flex flex-col gap-1.5">
						<span className="text-[11px] font-mono text-mute flex items-center gap-1.5">
							<Timer size={12} /> Sequence-length spread:{" "}
							<span className="text-ink1">{Math.round(params.spread * 100)}%</span>
						</span>
						<input
							type="range"
							min={0}
							max={0.9}
							step={0.05}
							value={params.spread}
							onChange={(e) => set("spread", Number(e.target.value))}
							className="w-full accent-emerald-400"
						/>
					</label>
				</div>

				<div className="mt-4 flex flex-wrap gap-2">
					<TechBadge label="toy: microbatch times Uniform[1-spread, 1+spread], mean 1" />
					<TechBadge label="12 steps per session, step order kept per session" color="text-sky-400" />
					<TechBadge label="async = exact greedy list scheduling, not sampling" color="text-amber-400" />
				</div>
			</SchematicCard>

			<div className="text-[12px] leading-relaxed text-ink3">
				<p className="font-mono font-semibold text-ink2 mb-1">What to try</p>
				<p>
					1. Start on <b className="text-ink1">One session</b> and move the spread slider
					from 0% to 90%: the speedup stays at 1.00x, because one session has a single
					chain of dependent steps and no other work to steal. 2. Switch to{" "}
					<b className="text-ink1">Four tenants, mixed lengths</b> and watch the barrier
					waste appear: sync utilization falls to about 70% while async stays near 99%.
					3. Switch to <b className="text-ink1">Few samples, many GPUs</b> and drop the
					samples per step to 1: the synchronized schedule leaves most GPUs empty on
					every step, and the speedup climbs toward the paper&apos;s 5.58x regime. The
					paper reports up to 1.90x concurrent and up to 5.58x with fewer samples than
					GPUs; this toy shows why the gain appears where it does.
				</p>
			</div>
		</div>
	);
};

export default MintZeroSimulation;
