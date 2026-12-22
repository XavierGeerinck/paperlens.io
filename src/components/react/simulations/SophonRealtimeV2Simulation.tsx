import React, { useMemo, useState } from "react";
import { RotateCcw, Clock, MessageSquare, Shield } from "lucide-react";
import { SchematicCard, SchematicButton, DataReadout, TechBadge } from "../SketchElements";

// ---------------------------------------------------------------------------
// A toy of the timing mechanism, not of the paper's experiments.
//
// The user finishes speaking at t = 0. The anchor makes its first sound at
// an invented 0.4 s and speaks in clauses of a length you control. The
// executive producer (EP) needs an invented reasoning time before it can
// support a verdict. Three strategies are compared on the same clock:
//
// - Answer directly: the first clause commits to a verdict. If the EP is
//   not done, the commitment is unsupported and may need a retraction.
// - Think first: no sound until reasoning is done, then commit. Supported,
//   at the price of dead air.
// - Speak early, commit late: the anchor speaks filler clauses that state
//   no verdict and no number, and commits at the first clause boundary at
//   or after the EP finishes. If the filler budget runs out first, the
//   anchor must pause, which is the honest cost of the policy.
//
// No accuracy is modelled here. The paper's measured numbers (spoken
// accuracy 83.1% to 97.6% and retractions 11.6% to 2.2% from the commitment
// policy alone, on 1,000 Big Bench Audio questions) are in the entry.
// ---------------------------------------------------------------------------

interface Params {
	reasoningSeconds: number;
	clauseSeconds: number;
	fillerBudget: number;
}

const FIRST_SOUND = 0.4; // invented toy constant, seconds
const WINDOW = 14; // timeline window, seconds

interface Strategy {
	label: string;
	firstSound: number;
	verdictAt: number;
	supported: boolean;
	deadAir: number;
	fillerClauses: number;
	note: string;
	color: string;
}

function strategies(p: Params): Strategy[] {
	const r = p.reasoningSeconds;
	const c = p.clauseSeconds;

	const direct: Strategy = {
		label: "Answer directly",
		firstSound: FIRST_SOUND,
		verdictAt: FIRST_SOUND,
		supported: r <= FIRST_SOUND,
		deadAir: FIRST_SOUND,
		fillerClauses: 0,
		note: r <= FIRST_SOUND ? "reasoning already done" : "commits before the EP can object",
		color: "#ff5c4d",
	};

	const thinkFirst: Strategy = {
		label: "Think first",
		firstSound: r + FIRST_SOUND,
		verdictAt: r + FIRST_SOUND,
		supported: true,
		deadAir: r + FIRST_SOUND,
		fillerClauses: 0,
		note: "correct, after silence",
		color: "#a8a49b",
	};

	// Filler clauses needed so the verdict clause starts at or after r.
	const needed = Math.max(0, Math.ceil((r - FIRST_SOUND) / c));
	const spokenFiller = Math.min(needed, p.fillerBudget);
	const verdictAt = FIRST_SOUND + needed * c;
	const fillerEndsAt = FIRST_SOUND + spokenFiller * c;
	const pause = Math.max(0, verdictAt - fillerEndsAt);

	const commitLate: Strategy = {
		label: "Speak early, commit late",
		firstSound: FIRST_SOUND,
		verdictAt,
		supported: true,
		deadAir: FIRST_SOUND + pause,
		fillerClauses: spokenFiller,
		note:
			pause > 0
				? `filler ran out, ${pause.toFixed(1)} s pause before the verdict`
				: "talks throughout, commits on support",
		color: "#5ccbeb",
	};

	return [direct, thinkFirst, commitLate];
}

const PRESETS: Record<string, { label: string; params: Params; note: string }> = {
	hard: {
		label: "Hard question",
		params: { reasoningSeconds: 6, clauseSeconds: 1.2, fillerBudget: 6 },
		note: "Reasoning needs 6 s. Answering directly commits almost immediately, unsupported. Thinking first is silent for over 6 s. The anchor fills the same window with clauses that commit to nothing, then states the verdict once the EP supports it.",
	},
	easy: {
		label: "Easy question",
		params: { reasoningSeconds: 1.2, clauseSeconds: 1.2, fillerBudget: 6 },
		note: "Reasoning is nearly done before the first clause ends. All three strategies converge, which is the point: the commitment policy costs little when there is little to wait for.",
	},
	starved: {
		label: "Filler runs out",
		params: { reasoningSeconds: 9, clauseSeconds: 0.8, fillerBudget: 4 },
		note: "The failure mode. Reasoning runs long and the anchor has only a few honest clauses. The policy still refuses an unsupported verdict, so the price shows up as a pause instead of a retraction.",
	},
};

const SophonRealtimeV2Simulation: React.FC = () => {
	const [params, setParams] = useState<Params>(PRESETS.hard.params);
	const [activePreset, setActivePreset] = useState<string>("hard");

	const result = useMemo(() => strategies(params), [params]);
	const commitLate = result[2];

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
				<span className={s.supported ? "text-emerald-400" : "text-rose-400"}>
					{s.supported ? "verdict supported" : "verdict unsupported"}
				</span>
				<span className="text-mute"> · {s.note}</span>
			</p>
			<div className="relative h-5 rounded bg-black/40 border border-slate-700/50 overflow-hidden">
				{/* dead air before first sound */}
				<div
					className="absolute top-0 h-full bg-slate-700/40"
					style={{ left: 0, width: pct(s.firstSound) }}
				/>
				{/* filler clauses */}
				{s.fillerClauses > 0 && (
					<div
						className="absolute top-0 h-full"
						style={{
							left: pct(s.firstSound),
							width: pct(s.fillerClauses * params.clauseSeconds),
							background:
								"repeating-linear-gradient(90deg, rgba(92, 203, 235,0.55) 0 10px, rgba(92, 203, 235,0.25) 10px 12px)",
						}}
					/>
				)}
				{/* verdict clause */}
				<div
					className="absolute top-0 h-full"
					style={{
						left: pct(s.verdictAt),
						width: pct(params.clauseSeconds),
						background: s.color,
					}}
				/>
				{/* EP finishes */}
				<div
					className="absolute top-0 h-full w-[2px] bg-amber-400"
					style={{ left: pct(params.reasoningSeconds) }}
					title="EP reasoning supports a verdict"
				/>
			</div>
		</div>
	);

	return (
		<div className="flex flex-col gap-4">
			<SchematicCard
				title="SOPHON-REALTIME V2 // COMMITMENT TIMING TOY"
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
					<SchematicButton onClick={() => applyPreset("hard")} icon={RotateCcw}>
						Reset
					</SchematicButton>
				</div>

				<p className="text-[13px] text-ink2 leading-relaxed mb-4">
					{activePreset === "custom"
						? "Custom settings. The amber line is when private reasoning can support a verdict. A verdict clause that starts before it is a guess the user has already heard."
						: PRESETS[activePreset].note}
				</p>

				<div className="grid grid-cols-2 md:grid-cols-4 gap-4 mb-4">
					<DataReadout
						label="FIRST SOUND, COMMIT LATE"
						value={`${commitLate.firstSound.toFixed(1)} s`}
					/>
					<DataReadout
						label="FIRST SOUND, THINK FIRST"
						value={`${result[1].firstSound.toFixed(1)} s`}
					/>
					<DataReadout
						label="VERDICT AT, COMMIT LATE"
						value={`${commitLate.verdictAt.toFixed(1)} s`}
					/>
					<DataReadout
						label="Filler clauses spoken"
						value={`${commitLate.fillerClauses}`}
					/>
				</div>

				{result.map(bar)}

				<p className="text-[11px] font-mono text-mute">
					Grey is silence, striped blue is filler that states no verdict and no number,
					the solid block is the verdict clause, and the amber line is when the
					executive producer finishes reasoning. The toy models timing only, never
					accuracy. In the paper, the commitment policy alone moved spoken accuracy
					from 83.1% to 97.6% and retractions from 11.6% to 2.2%.
				</p>
			</SchematicCard>

			<SchematicCard title="CONTROLS" status="drag a slider instead of trusting a figure">
				<div className="grid md:grid-cols-2 gap-x-6 gap-y-4">
					<label className="flex flex-col gap-1.5">
						<span className="text-[11px] font-mono text-mute flex items-center gap-1.5">
							<Clock size={12} /> Reasoning time the EP needs:{" "}
							<span className="text-ink1">{params.reasoningSeconds.toFixed(1)} s</span>
						</span>
						<input
							type="range"
							min={0.4}
							max={10}
							step={0.2}
							value={params.reasoningSeconds}
							onChange={(e) => set("reasoningSeconds", Number(e.target.value))}
							className="w-full accent-emerald-400"
						/>
					</label>

					<label className="flex flex-col gap-1.5">
						<span className="text-[11px] font-mono text-mute flex items-center gap-1.5">
							<MessageSquare size={12} /> Spoken clause length:{" "}
							<span className="text-ink1">{params.clauseSeconds.toFixed(1)} s</span>
						</span>
						<input
							type="range"
							min={0.6}
							max={2.5}
							step={0.1}
							value={params.clauseSeconds}
							onChange={(e) => set("clauseSeconds", Number(e.target.value))}
							className="w-full accent-emerald-400"
						/>
					</label>

					<label className="flex flex-col gap-1.5">
						<span className="text-[11px] font-mono text-mute flex items-center gap-1.5">
							<Shield size={12} /> Honest filler clauses available:{" "}
							<span className="text-ink1">{params.fillerBudget}</span>
						</span>
						<input
							type="range"
							min={0}
							max={10}
							step={1}
							value={params.fillerBudget}
							onChange={(e) => set("fillerBudget", Number(e.target.value))}
							className="w-full accent-emerald-400"
						/>
					</label>
				</div>

				<div className="mt-4 flex flex-wrap gap-2">
					<TechBadge label="toy: first sound fixed at an invented 0.4 s" />
					<TechBadge label="same reasoning time in all three bars" color="text-sky-400" />
					<TechBadge label="timing only, no accuracy modelled" color="text-amber-400" />
				</div>
			</SchematicCard>

			<div className="text-[12px] leading-relaxed text-ink3">
				<p className="font-mono font-semibold text-ink2 mb-1">What to try</p>
				<p>
					1. Start on <b className="text-ink1">Hard question</b>: answering directly
					commits before the amber line, thinking first leaves over 6 s of silence,
					and commit late talks through the same window without stating a verdict.
					2. Drag reasoning time down and watch the three bars converge, because the
					policy only earns its keep when thinking is slow. 3. Try{" "}
					<b className="text-ink1">Filler runs out</b> for the honest cost: when the
					anchor has nothing true left to say, the policy buys correctness with a
					pause instead of a retraction. The paper reports that trade at 0.34 s of
					extra delay to the first sound.
				</p>
			</div>
		</div>
	);
};

export default SophonRealtimeV2Simulation;
