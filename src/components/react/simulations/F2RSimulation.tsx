import React, { useMemo, useState } from "react";
import { RotateCcw, Repeat, Dices } from "lucide-react";
import { SchematicCard, SchematicButton, DataReadout, TechBadge } from "../SketchElements";

// ---------------------------------------------------------------------------
// A toy of the mechanism, not of a model.
//
// A question has an answer distribution: the top answer has probability p1
// (the slider), and four rivals share the rest equally. That distribution is
// the toy's own invention, chosen to make the tradeoff legible. Each rollout
// is one independent draw from it. F2R draws one at a time and stops when
// some answer has appeared m times (m = 2 is F2R); fixed-N majority voting
// draws N and takes the mode.
//
// The toy assumes the most likely answer is the right one, which is exactly
// the assumption self-consistency makes. So "agreement" here means the
// returned answer is the modal answer, a proxy for accuracy, not the paper's
// measured 79.5% of majority voting's improvement. The paper's numbers are
// in the entry.
//
// Two exactness notes. For m = 2 the mean stopping time is computed exactly:
// E[T] = sum_t P(T > t), and P(T > t) = t! * e_t(p), where e_t is the
// elementary symmetric sum of the answer probabilities (all t draws distinct).
// The Monte Carlo mean next to it should match, and does (2.67 vs 2.66 at
// p1 = 0.70 in the Python check). For m > 2 the mean comes from Monte Carlo
// only. The fixed-64 comparison uses the same toy distribution, so at low p1
// even 64 votes sometimes pick a rival; that is a real property of majority
// voting under a flat distribution, not a bug.
// ---------------------------------------------------------------------------

interface Params {
	topProb: number;
	repeatThreshold: number;
}

const RIVALS = 4;
const QUESTIONS = 4000;
const FIXED_N = 64;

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

/** Answer distribution: top answer p1, rivals share the rest equally. */
function distribution(p1: number): number[] {
	const rest = (1 - p1) / RIVALS;
	return [p1, rest, rest, rest, rest];
}

/** Elementary symmetric sums e_t of the probabilities, t = 0..K. */
function symmetricSums(p: number[]): number[] {
	const e = [1];
	for (const pi of p) {
		for (let t = e.length - 1; t >= 0; t--) {
			e[t + 1] = (e[t + 1] ?? 0) + e[t] * pi;
		}
	}
	return e;
}

function factorial(n: number): number {
	let f = 1;
	for (let i = 2; i <= n; i++) f *= i;
	return f;
}

/** Exact mean draws to the first repeat (m = 2 only). */
function exactMeanRollouts(p: number[]): number {
	const e = symmetricSums(p);
	let total = 0;
	for (let t = 0; t <= p.length; t++) {
		total += factorial(t) * (e[t] ?? 0);
	}
	return total;
}

function drawAnswer(rng: () => number, p: number[]): number {
	const r = rng();
	let acc = 0;
	for (let i = 0; i < p.length; i++) {
		acc += p[i];
		if (r < acc) return i;
	}
	return p.length - 1;
}

interface SimResult {
	meanRollouts: number;
	exactMean: number | null;
	modalAgreement: number;
	fixed3Agreement: number;
	fixed64Agreement: number;
	costVs64: number;
}

function simulate(p: Params): SimResult {
	const dist = distribution(p.topProb);
	const seed = Math.round(p.topProb * 10000) * 131 + p.repeatThreshold * 7919;

	// F2R: stop at the m-th repeat.
	const rng = mulberry32(seed);
	let totalRollouts = 0;
	let agreed = 0;
	for (let q = 0; q < QUESTIONS; q++) {
		const counts = [0, 0, 0, 0, 0];
		let t = 0;
		let winner = 0;
		while (true) {
			const a = drawAnswer(rng, dist);
			counts[a]++;
			t++;
			if (counts[a] >= p.repeatThreshold) {
				winner = a;
				break;
			}
		}
		totalRollouts += t;
		if (winner === 0) agreed++;
	}

	// Fixed-N majority vote: draw N, take the mode (first max wins ties).
	const fixedAgreement = (n: number, s: number): number => {
		const r2 = mulberry32(s);
		let ok = 0;
		for (let q = 0; q < QUESTIONS; q++) {
			const counts = [0, 0, 0, 0, 0];
			for (let i = 0; i < n; i++) counts[drawAnswer(r2, dist)]++;
			let best = 0;
			for (let i = 1; i < counts.length; i++) if (counts[i] > counts[best]) best = i;
			if (best === 0) ok++;
		}
		return ok / QUESTIONS;
	};

	const meanRollouts = totalRollouts / QUESTIONS;
	return {
		meanRollouts,
		exactMean: p.repeatThreshold === 2 ? exactMeanRollouts(dist) : null,
		modalAgreement: agreed / QUESTIONS,
		fixed3Agreement: fixedAgreement(3, seed + 17),
		fixed64Agreement: fixedAgreement(FIXED_N, seed + 101),
		costVs64: (meanRollouts / FIXED_N) * 100,
	};
}

interface DrawStep {
	answer: number;
	stopping: boolean;
}

/** One example question: the draw sequence until the m-th repeat. */
function exampleQuestion(p: Params): DrawStep[] {
	const dist = distribution(p.topProb);
	const rng = mulberry32(Math.round(p.topProb * 10000) * 17 + p.repeatThreshold * 104729);
	const counts = [0, 0, 0, 0, 0];
	const steps: DrawStep[] = [];
	while (true) {
		const a = drawAnswer(rng, dist);
		counts[a]++;
		const stopping = counts[a] >= p.repeatThreshold;
		steps.push({ answer: a, stopping });
		if (stopping || steps.length > 40) break;
	}
	return steps;
}

const ANSWER_LETTERS = ["A", "B", "C", "D", "E"];

const PRESETS: Record<string, { label: string; params: Params; note: string }> = {
	settled: {
		label: "Settled question",
		params: { topProb: 0.85, repeatThreshold: 2 },
		note: "The model is nearly sure: the top answer repeats almost at once, so F2R stops after about 2.3 draws and agrees with the modal answer 98% of the time. Buying 64 votes here is paying to confirm what two draws already said.",
	},
	typical: {
		label: "Typical",
		params: { topProb: 0.7, repeatThreshold: 2 },
		note: "Mean stopping time 2.67 draws, close to the paper's measured 2.64 average, at about 4% of a 64-vote budget. Agreement with the modal answer is 91%, against 92% for fixed 3-vote majority at slightly higher cost.",
	},
	open: {
		label: "Wide open",
		params: { topProb: 0.3, repeatThreshold: 2 },
		note: "The answers scatter, so the first repeat takes 3.5 draws on average and it is the modal answer only 37% of the time. This is the failure mode the paper's exact analysis exists for: early stopping is unsafe when the distribution is flat.",
	},
	fifth: {
		label: "Fifth repeat (m = 5)",
		params: { topProb: 0.6, repeatThreshold: 5 },
		note: "The paper's m = 5 setting: more rollouts, about 8.3 in this toy, and agreement with the modal answer rises to 98%, near the 64-vote reference at 13% of its cost. The paper measures parity with 64-vote majority voting at 11% of its rollouts.",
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

const drawStyle = (step: DrawStep): React.CSSProperties => {
	if (step.stopping) return { background: "rgba(52, 211, 153, 0.15)", color: "var(--mint)" };
	if (step.answer === 0) return { background: "rgba(56, 189, 248, 0.10)", color: "var(--aqua)" };
	return { background: "transparent", color: "var(--ink4)" };
};

const F2RSimulation: React.FC = () => {
	const [params, setParams] = useState<Params>(PRESETS.typical.params);
	const [activePreset, setActivePreset] = useState<string>("typical");
	const result = useMemo(() => simulate(params), [params]);
	const example = useMemo(() => exampleQuestion(params), [params]);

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
			<SchematicCard title="F2R // STOP AT THE FIRST REPEAT TOY" status="toy: answer distribution invented, paper numbers in the entry">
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
					<SchematicButton onClick={() => applyPreset("typical")} icon={RotateCcw}>
						Reset
					</SchematicButton>
				</div>

				<p className="text-[13px] text-ink2 leading-relaxed mb-4">
					{activePreset === "custom"
						? "Custom settings. The mean stopping time is the lever: a settled question stops in two draws, an open one keeps drawing, and the agreement with the modal answer is what that costs."
						: PRESETS[activePreset].note}
				</p>

				<div className="grid grid-cols-2 md:grid-cols-4 gap-4 mb-4">
					<DataReadout label="MEAN ROLLOUTS (F2R)" value={`${result.meanRollouts.toFixed(2)} draws`} />
					<DataReadout
						label="AGREES WITH MODAL ANSWER"
						value={`${Math.round(result.modalAgreement * 100)}%`}
					/>
					<DataReadout label="COST VS 64-VOTE MAJORITY" value={`${result.costVs64.toFixed(1)}%`} />
					<DataReadout
						label="FIXED 3-VOTE AGREEMENT"
						value={`${Math.round(result.fixed3Agreement * 100)}%`}
					/>
				</div>

				<div className="flex flex-col gap-3 mb-4">
					<Bar
						label="Mean rollouts vs a 64-vote budget (shorter is cheaper)"
						value={result.meanRollouts / FIXED_N}
						display={`${result.meanRollouts.toFixed(2)} of 64 draws`}
						color="var(--mint)"
					/>
					<Bar
						label="Agreement with the modal answer (higher is safer)"
						value={result.modalAgreement}
						display={`${Math.round(result.modalAgreement * 100)}% (64-vote: ${Math.round(result.fixed64Agreement * 100)}%)`}
						color="var(--aqua)"
					/>
				</div>

				{result.exactMean !== null && (
					<p className="text-[11px] font-mono text-mute mb-4">
						Exact mean stopping time for m = 2: {result.exactMean.toFixed(2)} draws (Monte Carlo:{" "}
						{result.meanRollouts.toFixed(2)}). The two should match; the exact value comes from the
						elementary symmetric sums of the answer distribution, not from sampling.
					</p>
				)}

				<div className="border border-bg2 rounded bg-bg0h p-3 overflow-x-auto">
					<div className="min-w-[560px]">
						<div className="flex flex-wrap gap-1">
							{example.map((s, i) => (
								<span
									key={i}
									className="text-center rounded px-2 py-1 text-[11px] font-mono"
									style={drawStyle(s)}
								>
									{ANSWER_LETTERS[s.answer]}
									{s.stopping ? " ✓" : ""}
								</span>
							))}
						</div>
					</div>
					<p className="text-[11px] font-mono text-mute mt-2">
						One example question, drawn from your settings. A is the modal answer, B to E are rivals. Green
						is the draw that repeats an answer and stops the sampling; the returned answer is that repeated
						one.
					</p>
				</div>
			</SchematicCard>

			<SchematicCard title="CONTROLS" status="drag a slider instead of trusting a figure">
				<div className="grid md:grid-cols-2 gap-x-6 gap-y-4">
					<label className="flex flex-col gap-1.5">
						<span className="text-[11px] font-mono text-mute flex items-center gap-1.5">
							<Dices size={12} /> Top answer probability (how settled the question is):{" "}
							<span className="text-ink1">{Math.round(params.topProb * 100)}%</span>
						</span>
						<input
							type="range"
							min={0.3}
							max={0.95}
							step={0.01}
							value={params.topProb}
							onChange={(e) => set("topProb", Number(e.target.value))}
							className="w-full accent-emerald-400"
						/>
					</label>

					<label className="flex flex-col gap-1.5">
						<span className="text-[11px] font-mono text-mute flex items-center gap-1.5">
							<Repeat size={12} /> Repeat threshold m (stop at the m-th repeat):{" "}
							<span className="text-ink1">{params.repeatThreshold}</span>
						</span>
						<input
							type="range"
							min={2}
							max={5}
							step={1}
							value={params.repeatThreshold}
							onChange={(e) => set("repeatThreshold", Number(e.target.value))}
							className="w-full accent-emerald-400"
						/>
					</label>
				</div>

				<div className="mt-4 flex flex-wrap gap-2">
					<TechBadge label="toy distribution: top answer p1, 4 rivals share the rest" />
					<TechBadge label="4,000 simulated questions per setting" color="text-sky-400" />
					<TechBadge label="agreement = returned answer is the modal one" color="text-amber-400" />
				</div>
			</SchematicCard>

			<div className="text-[12px] leading-relaxed text-ink3">
				<p className="font-mono font-semibold text-ink2 mb-1">What to try</p>
				<p>
					1. Start on <b className="text-ink1">Settled question</b>, then switch to <b className="text-ink1">Wide open</b>,
					same rule, and watch the mean rollouts rise from 2.3 to 3.5 while agreement falls from 98% to 37%:
					that is the safety condition, stated as a dial. 2. Raise m from 2 to 5 at the same top probability
					and watch agreement climb while cost stays near a tenth of the 64-vote budget. 3. Drop the top
					probability to 30% and compare F2R with fixed 3-vote majority: the fixed vote agrees with the modal
					answer more often here, because F2R stops on the first coincidence. The paper reports 79.5% of
					majority voting&apos;s improvement at 4% of its cost; this toy shows why the saving is real and where
					it breaks.
				</p>
			</div>
		</div>
	);
};

export default F2RSimulation;
