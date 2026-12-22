import React, { useMemo, useState } from "react";
import { RotateCcw, Clock, PauseCircle, Shield } from "lucide-react";
import { SchematicCard, SchematicButton, DataReadout } from "../SketchElements";

// ---------------------------------------------------------------------------
// A toy of the timing mechanism, not of the paper's experiments.
//
// The left arm must wait for its partner. Demonstrations taught a typical
// wait (invented). The partner actually pauses for a duration you control.
// Four strategies are compared on the same clock:
//
// - Leaky chunk (baseline): departs at the demonstration wait, whatever
//   the partner does, because the training chunk contained the departure.
// - Held still (oracle): departs exactly when the partner is ready.
// - Fermata, replace or mask: the departure is removed from supervision,
//   so the policy waits for the partner. Modelled as departing on time.
// - Fermata, wait detector: holds the arm, with an invented detector lag.
//
// No success rate is modelled here. The paper's measured numbers (pi-0.5
// 46% to 10% under a long pause, full 46% held still, Fermata 10% to
// 27-34%, physical robot 22% to 50% under an 8 s pause) are in the entry.
// ---------------------------------------------------------------------------

interface Params {
	demoWait: number;
	partnerPause: number;
	detectorLag: number;
}

const WINDOW = 12;

interface Strategy {
	label: string;
	departsAt: number;
	earlyBy: number;
	lateBy: number;
	note: string;
	color: string;
}

function strategies(p: Params): Strategy[] {
	const ready = p.partnerPause;
	const mk = (label: string, departsAt: number, color: string, okNote: string): Strategy => {
		const earlyBy = Math.max(0, ready - departsAt);
		const lateBy = Math.max(0, departsAt - ready);
		return {
			label,
			departsAt,
			earlyBy,
			lateBy,
			note:
				earlyBy > 0.05
					? `leaves ${earlyBy.toFixed(1)} s before the partner is ready`
					: lateBy > 0.05
						? `waits ${lateBy.toFixed(1)} s after the partner is ready`
						: okNote,
			color,
		};
	};
	return [
		mk("Leaky action chunk", p.demoWait, "#ff5c4d", "partner matched the demonstrations"),
		mk("Held still (oracle)", ready, "#a8a49b", "departs when the partner is ready"),
		mk("Fermata: replace or mask", ready, "#5ccbeb", "no departure in the training target"),
		mk("Fermata: wait detector", ready + p.detectorLag, "#5ccbeb", "held until ready"),
	];
}

const PRESETS: Record<string, { label: string; params: Params; note: string }> = {
	long: {
		label: "Long pause",
		params: { demoWait: 2, partnerPause: 8, detectorLag: 0.4 },
		note: "The partner pauses for 8 s, far beyond the 2 s wait in the demonstrations. The leaky policy departs on its learned clock, 6 s early. Fermata waits for the partner instead.",
	},
	matched: {
		label: "Partner on schedule",
		params: { demoWait: 2, partnerPause: 2, detectorLag: 0.4 },
		note: "The partner matches the demonstrations. Every strategy departs on time, which is why the leak hides in training and in unshifted evaluation.",
	},
	fast: {
		label: "Partner faster",
		params: { demoWait: 4, partnerPause: 1.5, detectorLag: 0.4 },
		note: "The partner is ready early. The leaky policy still waits out its learned clock. A clock is wrong in both directions, it is just only dangerous in one.",
	},
};

const FermataSimulation: React.FC = () => {
	const [params, setParams] = useState<Params>(PRESETS.long.params);
	const [activePreset, setActivePreset] = useState<string>("long");
	const result = useMemo(() => strategies(params), [params]);

	const set = <K extends keyof Params>(key: K, value: Params[K]) => {
		setParams((prev) => ({ ...prev, [key]: value }));
		setActivePreset("custom");
	};
	const applyPreset = (key: string) => {
		setParams(PRESETS[key].params);
		setActivePreset(key);
	};
	const pct = (t: number) => `${Math.min(100, (t / WINDOW) * 100)}%`;

	const bar = (s: Strategy) => (
		<div key={s.label} className="mb-3">
			<p className="text-[11px] font-mono text-mute mb-1">
				{s.label}{" "}
				<span className={s.earlyBy > 0.05 ? "text-rose-400" : "text-emerald-400"}>
					{s.earlyBy > 0.05 ? "early departure" : "waits properly"}
				</span>
				<span className="text-mute"> · {s.note}</span>
			</p>
			<div className="relative h-5 rounded bg-black/40 border border-slate-700/50 overflow-hidden">
				<div
					className="absolute top-0 h-full bg-slate-700/40"
					style={{ left: 0, width: pct(s.departsAt) }}
				/>
				<div
					className="absolute top-0 h-full"
					style={{ left: pct(s.departsAt), width: pct(1), background: s.color }}
				/>
				<div
					className="absolute top-0 h-full w-[2px] bg-amber-400"
					style={{ left: pct(params.partnerPause) }}
					title="Partner ready"
				/>
			</div>
		</div>
	);

	return (
		<div className="flex flex-col gap-4">
			<SchematicCard
				title="FERMATA // WAITING TOY"
				status="toy: timings invented, paper numbers in the entry"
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
					<SchematicButton onClick={() => applyPreset("long")} icon={RotateCcw}>
						Reset
					</SchematicButton>
				</div>
				<p className="text-[13px] text-ink2 leading-relaxed mb-4">
					{activePreset === "custom"
						? "Custom settings. The amber line is when the partner is ready. A departure block before it means the arm left while it should have been waiting."
						: PRESETS[activePreset].note}
				</p>
				<div className="grid grid-cols-2 md:grid-cols-4 gap-4 mb-4">
					<DataReadout label="Partner ready at" value={`${params.partnerPause.toFixed(1)} s`} />
					<DataReadout label="Demo wait learned" value={`${params.demoWait.toFixed(1)} s`} />
					<DataReadout
						label="Leaky departs early by"
						value={`${result[0].earlyBy.toFixed(1)} s`}
					/>
					<DataReadout
						label="Detector late by"
						value={`${result[3].lateBy.toFixed(1)} s`}
					/>
				</div>
				{result.map(bar)}
				<p className="text-[11px] font-mono text-mute">
					Grey is waiting, the solid block is the departure, and the amber line is when
					the partner is ready. The toy models timing only, never success. In the paper,
					a long pause took pi-0.5 from 46% to 10%, holding still recovered the full 46%,
					and each Fermata remedy reached 27% to 34%.
				</p>
			</SchematicCard>

			<SchematicCard title="CONTROLS" status="drag a slider instead of trusting a figure">
				<div className="grid md:grid-cols-2 gap-x-6 gap-y-4">
					<label className="flex flex-col gap-1.5">
						<span className="text-[11px] font-mono text-mute flex items-center gap-1.5">
							<PauseCircle size={12} /> Partner pause:{" "}
							<span className="text-ink1">{params.partnerPause.toFixed(1)} s</span>
						</span>
						<input
							type="range" min={0.5} max={10} step={0.5} value={params.partnerPause}
							onChange={(e) => set("partnerPause", Number(e.target.value))}
							className="w-full accent-emerald-400"
						/>
					</label>
					<label className="flex flex-col gap-1.5">
						<span className="text-[11px] font-mono text-mute flex items-center gap-1.5">
							<Clock size={12} /> Wait taught by demonstrations:{" "}
							<span className="text-ink1">{params.demoWait.toFixed(1)} s</span>
						</span>
						<input
							type="range" min={0.5} max={8} step={0.5} value={params.demoWait}
							onChange={(e) => set("demoWait", Number(e.target.value))}
							className="w-full accent-emerald-400"
						/>
					</label>
					<label className="flex flex-col gap-1.5">
						<span className="text-[11px] font-mono text-mute flex items-center gap-1.5">
							<Shield size={12} /> Wait detector lag:{" "}
							<span className="text-ink1">{params.detectorLag.toFixed(1)} s</span>
						</span>
						<input
							type="range" min={0} max={2} step={0.1} value={params.detectorLag}
							onChange={(e) => set("detectorLag", Number(e.target.value))}
							className="w-full accent-emerald-400"
						/>
					</label>
				</div>
				<p className="text-[11px] font-mono text-mute mt-4">
					What to try: set the partner pause far beyond the demonstration wait, then bring
					it back to match. The leak only shows when timing shifts.
				</p>
			</SchematicCard>
		</div>
	);
};

export default FermataSimulation;
