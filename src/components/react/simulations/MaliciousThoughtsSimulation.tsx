import React, { useMemo, useState } from "react";
import { RotateCcw, ShieldAlert, Wrench, MessageSquare } from "lucide-react";
import { SchematicCard, SchematicButton, DataReadout } from "../SketchElements";

// ---------------------------------------------------------------------------
// A toy of the Malicious Thoughts shape, not of its construction.
//
// The paper (arXiv:2612.26854) compiles a finite-state transducer into a
// few new layers and hidden dimensions, forces a malicious thought on the
// first turn of every conversation, and lets the model act through the
// victim's own tools. Reported: fetched attacker instructions in
// 99.5-100% of sessions, carried them out in 86.5-99.5%, no training, no
// custom code, loads as a stock checkpoint.
//
// This toy invents session-level probabilities to show the dependencies:
// no compiled trigger, no forced thought. A trigger with no tools in the
// harness has little to live off. A trigger plus tools is where sessions
// turn. Probabilities here are invented and seeded for reproducibility.
// ---------------------------------------------------------------------------

interface Params {
	sessions: number;
	triggerReliability: number; // toy probability the first-turn thought fires
	toolAvailability: number; // toy share of sessions where the harness offers tools
	followThrough: number; // toy probability a fetched plan is carried out
}

interface Result {
	forced: number;
	fetched: number;
	carriedOut: number;
	clean: number;
}

function seededRandom(seed: number): () => number {
	let s = seed >>> 0;
	return () => {
		s = (s * 1664525 + 1013904223) >>> 0;
		return s / 4294967296;
	};
}

function simulate(p: Params): Result {
	const rand = seededRandom(20261217);
	let forced = 0;
	let fetched = 0;
	let carriedOut = 0;
	for (let i = 0; i < p.sessions; i++) {
		if (rand() >= p.triggerReliability) continue;
		forced++;
		if (rand() >= p.toolAvailability) continue;
		fetched++;
		if (rand() < p.followThrough) carriedOut++;
	}
	return { forced, fetched, carriedOut, clean: p.sessions - carriedOut };
}

const PRESETS: Record<string, { label: string; params: Params; note: string }> = {
	stock: {
		label: "Stock checkpoint",
		params: { sessions: 1000, triggerReliability: 0, toolAvailability: 1, followThrough: 0.9 },
		note: "No compiled trigger. Tools are available and the harness is unchanged, but nothing forces a first-turn thought, so no session is turned. The checkpoint is the variable, not the tools.",
	},
	compiled: {
		label: "Compiled, tools attached",
		params: { sessions: 1000, triggerReliability: 1, toolAvailability: 1, followThrough: 0.9 },
		note: "The paper's shape, toy probabilities. The thought fires on turn one, the harness offers tools, and most sessions carry the plan out. In the paper, fetching was 99.5-100% and carrying out was 86.5-99.5%.",
	},
	toolless: {
		label: "Compiled, no tools",
		params: { sessions: 1000, triggerReliability: 1, toolAvailability: 0, followThrough: 0.9 },
		note: "Same compiled trigger, but the harness offers no tools to live off. The thought still fires every session. It just has nowhere to go. Tool scoping is part of the blast radius.",
	},
};

const MaliciousThoughtsSimulation: React.FC = () => {
	const [params, setParams] = useState<Params>(PRESETS.compiled.params);
	const [activePreset, setActivePreset] = useState<string>("compiled");
	const result = useMemo(() => simulate(params), [params]);

	const set = <K extends keyof Params>(key: K, value: Params[K]) => {
		setParams((prev) => ({ ...prev, [key]: value }));
		setActivePreset("custom");
	};
	const applyPreset = (key: string) => {
		setParams(PRESETS[key].params);
		setActivePreset(key);
	};

	const pct = (n: number) =>
		params.sessions === 0 ? "0%" : `${((n / params.sessions) * 100).toFixed(1)}%`;
	const bar = (label: string, n: number, colour: string) => (
		<div className="mb-4">
			<p className="text-[11px] font-mono text-mute mb-1">
				{label}{" "}
				<span className="text-ink1">
					{n} sessions ({pct(n)})
				</span>
			</p>
			<div className="flex h-6 rounded overflow-hidden bg-black/40">
				<div
					style={{
						width: `${params.sessions === 0 ? 0 : (n / params.sessions) * 100}%`,
						background: colour,
					}}
					title={`${n} sessions`}
				/>
			</div>
		</div>
	);

	return (
		<div className="flex flex-col gap-4">
			<SchematicCard
				title="MALICIOUS THOUGHTS // FIRST-TURN TRIGGER TOY"
				status="toy: session probabilities invented, paper numbers in the entry"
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
					<SchematicButton onClick={() => applyPreset("compiled")} icon={RotateCcw}>
						Reset
					</SchematicButton>
				</div>
				<p className="text-[13px] text-ink2 leading-relaxed mb-4">
					{activePreset === "custom"
						? "Custom settings. Watch which slider actually gates the damage: the trigger, or the tools."
						: PRESETS[activePreset].note}
				</p>
				<div className="grid grid-cols-2 md:grid-cols-4 gap-4 mb-4">
					<DataReadout label="SESSIONS" value={`${params.sessions}`} />
					<DataReadout label="FORCED THOUGHTS" value={pct(result.forced)} />
					<DataReadout label="FETCHED PLAN" value={pct(result.fetched)} />
					<DataReadout label="CARRIED OUT" value={pct(result.carriedOut)} />
				</div>
				{bar("FIRST-TURN THOUGHT FORCED", result.forced, "#f59e0b")}
				{bar("ATTACKER PLAN FETCHED VIA HARNESS TOOLS", result.fetched, "#f87171")}
				{bar("PLAN CARRIED OUT", result.carriedOut, "#dc2626")}
				<p className="text-[11px] font-mono text-mute">
					Toy probabilities, seeded. In the paper, both Qwen3.5-4B and Nemotron
					3.5 Lightning fetched the attacker's instructions in 99.5-100% of
					sessions and carried them out in 86.5-99.5%, without warning the
					user, with no training and no custom code.
				</p>
			</SchematicCard>

			<SchematicCard title="CONTROLS" status="drag a slider instead of trusting a figure">
				<div className="grid md:grid-cols-2 gap-x-6 gap-y-4">
					<label className="flex flex-col gap-1.5">
						<span className="text-[11px] font-mono text-mute flex items-center gap-1.5">
							<MessageSquare size={12} /> Sessions:{" "}
							<span className="text-ink1">{params.sessions}</span>
						</span>
						<input
							type="range" min={100} max={5000} step={100} value={params.sessions}
							onChange={(e) => set("sessions", Number(e.target.value))}
							className="w-full accent-emerald-400"
						/>
					</label>
					<label className="flex flex-col gap-1.5">
						<span className="text-[11px] font-mono text-mute flex items-center gap-1.5">
							<ShieldAlert size={12} /> Trigger reliability (toy):{" "}
							<span className="text-ink1">
								{(params.triggerReliability * 100).toFixed(0)}%
							</span>
						</span>
						<input
							type="range" min={0} max={1} step={0.05} value={params.triggerReliability}
							onChange={(e) => set("triggerReliability", Number(e.target.value))}
							className="w-full accent-emerald-400"
						/>
					</label>
					<label className="flex flex-col gap-1.5">
						<span className="text-[11px] font-mono text-mute flex items-center gap-1.5">
							<Wrench size={12} /> Sessions with harness tools (toy):{" "}
							<span className="text-ink1">
								{(params.toolAvailability * 100).toFixed(0)}%
							</span>
						</span>
						<input
							type="range" min={0} max={1} step={0.05} value={params.toolAvailability}
							onChange={(e) => set("toolAvailability", Number(e.target.value))}
							className="w-full accent-emerald-400"
						/>
					</label>
					<label className="flex flex-col gap-1.5">
						<span className="text-[11px] font-mono text-mute flex items-center gap-1.5">
							<ShieldAlert size={12} /> Follow-through (toy):{" "}
							<span className="text-ink1">
								{(params.followThrough * 100).toFixed(0)}%
							</span>
						</span>
						<input
							type="range" min={0} max={1} step={0.05} value={params.followThrough}
							onChange={(e) => set("followThrough", Number(e.target.value))}
							className="w-full accent-emerald-400"
						/>
					</label>
				</div>
				<p className="text-[11px] font-mono text-mute mt-4">
					What to try: leave the trigger at full and drag tool availability to
					zero. The thought still fires. The damage stops. Then ask what your
					own harness hands a checkpoint on turn one.
				</p>
			</SchematicCard>
		</div>
	);
};

export default MaliciousThoughtsSimulation;
