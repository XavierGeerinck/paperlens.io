import React, { useMemo, useState } from "react";
import { RotateCcw, Eraser, Hourglass, Layers, Shuffle } from "lucide-react";
import { SchematicCard, SchematicButton, DataReadout } from "../SketchElements";

// ---------------------------------------------------------------------------
// A toy of key-selective erasure, not of the paper's experiments.
//
// Facts are written over time, each with an invented key vector. A share
// of writes are overwrites of an earlier fact. The overwrite's key is a
// drifted copy of its predecessor's key: small drift means the new write
// clearly addresses the same fact, large drift means it barely resembles
// what it replaces. Three memory policies are compared:
//
// - Append-only: nothing is ever removed. Memory grows with every write
//   and stale predecessors stay resident, competing at read time.
// - Age decay: nothing is removed, but a fact's strength fades as
//   exp(-age / tau). Persistent early facts fade with the rubbish.
// - Key-selective erasure (the Delta-Softmax idea, toy version): an
//   overwrite erases its predecessor only if the cosine between the new
//   key and the old key clears a threshold. Survivors keep full
//   strength: zero decay, however old they are. If the key drifted too
//   far, or the threshold is set too high, the stale entry survives.
//
// Keys, drift and overwrite events are invented and deterministic
// (seeded), so presets are reproducible. The paper's measured numbers
// (exact zero decay on co-aged facts, 0.0 B/tok in 3:1 hybrids, 54.87%
// vs 53.28% on LongBench v2 in a fixed 2048 MB pool, 262K state shrunk
// 12.0x) are in the entry, not in this toy.
// ---------------------------------------------------------------------------

const DIM = 32;

interface Params {
	writes: number;
	overwriteShare: number;
	threshold: number;
	drift: number;
	tau: number;
}

interface Result {
	appendResident: number;
	appendStale: number;
	deltaResident: number;
	deltaStale: number;
	erased: number;
	decayStrength: number;
}

function seededRandom(seed: number): () => number {
	let s = seed >>> 0;
	return () => {
		s = (s * 1664525 + 1013904223) >>> 0;
		return s / 4294967296;
	};
}

function simulate(p: Params): Result {
	const rand = seededRandom(20261216);
	const randomKey = (): number[] => {
		const v = Array.from({ length: DIM }, () =>
			(rand() + rand() + rand() + rand() - 2),
		);
		const norm = Math.sqrt(v.reduce((sum, x) => sum + x * x, 0));
		return v.map((x) => x / norm);
	};

	interface Entry {
		key: number[];
		bornAt: number;
		superseded: boolean;
		erased: boolean;
	}
	const entries: Entry[] = [];
	const live: number[] = []; // index of current version per fact

	for (let t = 0; t < p.writes; t++) {
		const isOverwrite = live.length > 0 && rand() < p.overwriteShare;
		if (isOverwrite) {
			const slot = Math.floor(rand() * live.length);
			const old = entries[live[slot]];
			old.superseded = true;
			const noise = randomKey();
			const raw = old.key.map((x, i) => x + p.drift * noise[i]);
			const norm = Math.sqrt(raw.reduce((sum, x) => sum + x * x, 0));
			const key = raw.map((x) => x / norm);
			const cosine = key.reduce((sum, x, i) => sum + x * old.key[i], 0);
			if (cosine > p.threshold) old.erased = true;
			entries.push({ key, bornAt: t, superseded: false, erased: false });
			live[slot] = entries.length - 1;
		} else {
			entries.push({ key: randomKey(), bornAt: t, superseded: false, erased: false });
			live.push(entries.length - 1);
		}
	}

	const resident = entries.filter((e) => !e.erased);
	const persistent = entries.filter(
		(e) => !e.superseded && e.bornAt < p.writes / 4,
	);
	const decayStrength =
		persistent.length === 0
			? 0
			: persistent.reduce(
					(sum, e) => sum + Math.exp(-(p.writes - e.bornAt) / p.tau),
					0,
				) / persistent.length;

	return {
		appendResident: entries.length,
		appendStale: entries.filter((e) => e.superseded).length,
		deltaResident: resident.length,
		deltaStale: resident.filter((e) => e.superseded).length,
		erased: entries.filter((e) => e.erased).length,
		decayStrength,
	};
}

const PRESETS: Record<string, { label: string; params: Params; note: string }> = {
	drafts: {
		label: "Many overwritten drafts",
		params: { writes: 400, overwriteShare: 0.45, threshold: 0.7, drift: 0.2, tau: 120 },
		note: "Almost half of all writes overwrite an earlier fact, and overwrite keys still resemble their predecessors. Append-only memory keeps every stale version resident. Key-selective erasure removes them at write time, while early persistent facts keep full strength instead of fading by age.",
	},
	drift: {
		label: "Keys drift too far",
		params: { writes: 400, overwriteShare: 0.45, threshold: 0.7, drift: 1.2, tau: 120 },
		note: "Same overwrite rate, but each new key barely resembles the fact it replaces. Most overwrites fail the cosine test, so stale entries survive erasure. Addressing only works if the address still points at the predecessor.",
	},
	strict: {
		label: "Threshold too high",
		params: { writes: 400, overwriteShare: 0.45, threshold: 0.98, drift: 0.2, tau: 120 },
		note: "Clean keys, impossible threshold. Only near-identical overwrites erase anything, and the rest of the stale share stays resident. The threshold is where selectivity and coverage trade off.",
	},
};

const DeltaSoftmaxSimulation: React.FC = () => {
	const [params, setParams] = useState<Params>(PRESETS.drafts.params);
	const [activePreset, setActivePreset] = useState<string>("drafts");
	const result = useMemo(() => simulate(params), [params]);

	const set = <K extends keyof Params>(key: K, value: Params[K]) => {
		setParams((prev) => ({ ...prev, [key]: value }));
		setActivePreset("custom");
	};
	const applyPreset = (key: string) => {
		setParams(PRESETS[key].params);
		setActivePreset(key);
	};

	const maxResident = Math.max(result.appendResident, result.deltaResident, 1);
	const bar = (label: string, resident: number, stale: number, colour: string) => (
		<div className="mb-4">
			<p className="text-[11px] font-mono text-mute mb-1">
				{label}{" "}
				<span className="text-ink1">
					{resident} resident, {stale} stale
				</span>
			</p>
			<div className="flex h-6 rounded overflow-hidden bg-black/40">
				<div
					style={{
						width: `${((resident - stale) / maxResident) * 100}%`,
						background: colour,
					}}
					title={`${resident - stale} current entries`}
				/>
				<div
					style={{
						width: `${(stale / maxResident) * 100}%`,
						background: "#ff5c4d",
					}}
					title={`${stale} stale entries still resident`}
				/>
			</div>
		</div>
	);

	return (
		<div className="flex flex-col gap-4">
			<SchematicCard
				title="DELTA-SOFTMAX // Key-selective erasure TOY"
				status="toy: keys, drift and overwrites invented, paper numbers in the entry"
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
					<SchematicButton onClick={() => applyPreset("drafts")} icon={RotateCcw}>
						Reset
					</SchematicButton>
				</div>
				<p className="text-[13px] text-ink2 leading-relaxed mb-4">
					{activePreset === "custom"
						? "Custom settings. Watch the red stale share, and whether erasure or age decay is doing the forgetting."
						: PRESETS[activePreset].note}
				</p>
				<div className="grid grid-cols-2 md:grid-cols-4 gap-4 mb-4">
					<DataReadout label="WRITES" value={`${params.writes}`} />
					<DataReadout label="Entries erased" value={`${result.erased}`} />
					<DataReadout
						label="EARLY FACTS, DECAY STRENGTH"
						value={`${(result.decayStrength * 100).toFixed(0)}%`}
					/>
					<DataReadout label="EARLY FACTS, ERASURE" value="100% if not overwritten" />
				</div>
				{bar(
					"Append-only memory",
					result.appendResident,
					result.appendStale,
					"rgba(168, 164, 155,0.55)",
				)}
				{bar(
					"Key-selective erasure",
					result.deltaResident,
					result.deltaStale,
					"#5ccbeb",
				)}
				<p className="text-[11px] font-mono text-mute">
					Red is stale entries still resident, competing with their replacements.
					Age decay would also shrink the early facts to the strength shown
					above, overwritten or not. In the paper, Delta-Softmax reported exact
					zero decay on co-aged facts, 54.87% vs 53.28% against full memory on
					LongBench v2 in a fixed 2048 MB pool, and 262K state shrunk 12.0x at
					0.0 B/tok.
				</p>
			</SchematicCard>

			<SchematicCard title="CONTROLS" status="drag a slider instead of trusting a figure">
				<div className="grid md:grid-cols-2 gap-x-6 gap-y-4">
					<label className="flex flex-col gap-1.5">
						<span className="text-[11px] font-mono text-mute flex items-center gap-1.5">
							<Layers size={12} /> Writes over time:{" "}
							<span className="text-ink1">{params.writes}</span>
						</span>
						<input
							type="range" min={50} max={1000} step={10} value={params.writes}
							onChange={(e) => set("writes", Number(e.target.value))}
							className="w-full accent-emerald-400"
						/>
					</label>
					<label className="flex flex-col gap-1.5">
						<span className="text-[11px] font-mono text-mute flex items-center gap-1.5">
							<Eraser size={12} /> Overwrite share:{" "}
							<span className="text-ink1">
								{(params.overwriteShare * 100).toFixed(0)}%
							</span>
						</span>
						<input
							type="range" min={0} max={0.8} step={0.05} value={params.overwriteShare}
							onChange={(e) => set("overwriteShare", Number(e.target.value))}
							className="w-full accent-emerald-400"
						/>
					</label>
					<label className="flex flex-col gap-1.5">
						<span className="text-[11px] font-mono text-mute flex items-center gap-1.5">
							<Eraser size={12} /> Erasure cosine threshold:{" "}
							<span className="text-ink1">{params.threshold.toFixed(2)}</span>
						</span>
						<input
							type="range" min={0} max={0.99} step={0.01} value={params.threshold}
							onChange={(e) => set("threshold", Number(e.target.value))}
							className="w-full accent-emerald-400"
						/>
					</label>
					<label className="flex flex-col gap-1.5">
						<span className="text-[11px] font-mono text-mute flex items-center gap-1.5">
							<Shuffle size={12} /> Overwrite key drift:{" "}
							<span className="text-ink1">{params.drift.toFixed(2)}</span>
						</span>
						<input
							type="range" min={0} max={2} step={0.05} value={params.drift}
							onChange={(e) => set("drift", Number(e.target.value))}
							className="w-full accent-emerald-400"
						/>
					</label>
					<label className="flex flex-col gap-1.5">
						<span className="text-[11px] font-mono text-mute flex items-center gap-1.5">
							<Hourglass size={12} /> Age-decay time constant:{" "}
							<span className="text-ink1">{params.tau} writes</span>
						</span>
						<input
							type="range" min={20} max={500} step={10} value={params.tau}
							onChange={(e) => set("tau", Number(e.target.value))}
							className="w-full accent-emerald-400"
						/>
					</label>
				</div>
				<p className="text-[11px] font-mono text-mute mt-4">
					What to try: raise the overwrite share and watch append-only memory
					fill with red, then raise key drift until erasure stops catching the
					stale entries. Selective is the whole point.
				</p>
			</SchematicCard>
		</div>
	);
};

export default DeltaSoftmaxSimulation;
