import React, { useMemo, useState } from "react";
import { RotateCcw, ListOrdered, Scale, Shuffle } from "lucide-react";
import { SchematicCard, SchematicButton, DataReadout } from "../SketchElements";

// ---------------------------------------------------------------------------
// A toy of the balancing mechanism, not of the paper's experiments.
//
// K options have invented true qualities, best last in the caller's order.
// The scorer adds an invented position bonus to options in the first half
// of a Layout. Three strategies are compared:
//
// - One Layout: score once, in the caller's order. Position votes.
// - Every order: average over all K! Layouts. Exact, and unaffordable.
//   Shown as a count, never computed.
// - Binary Balanced: 2 log2(K) Layouts in this toy. Layout l puts options
//   whose l-th binary digit is 0 in the first half, plus the complement
//   Layout, so every option spends exactly half the Layouts in the
//   favoured half and the bonus cancels. Still O(log K).
//
// The step bonus is invented to make cancellation exact and visible. Real
// order bias is smoother, which is why the paper says "largely reduces".
// The paper's measured numbers (O(log K) Layouts, 16 models, 18
// benchmarks, higher accuracy at 1.3 to 3.8x lower latency, matching or
// exceeding reasoning on most models at 8.5 to 156x lower latency) are
// in the entry.
// ---------------------------------------------------------------------------

interface Params {
	k: number;
	bias: number;
	gap: number;
}

interface Result {
	layouts: number;
	allOrders: number;
	oneWinner: number;
	balancedWinner: number;
	trueBest: number;
	oneResidual: number;
	balancedResidual: number;
	oneScores: number[];
	balancedScores: number[];
	qualities: number[];
}

function factorial(n: number): number {
	let f = 1;
	for (let i = 2; i <= n; i++) f *= i;
	return f;
}

function simulate(p: Params): Result {
	const { k, bias, gap } = p;
	// Best option last in the caller's order, qualities spaced by gap.
	const qualities = Array.from({ length: k }, (_, i) => i * gap);
	const trueBest = k - 1;
	const layoutCount = 2 * Math.round(Math.log2(k));

	const scoreLayout = (order: number[]): number[] => {
		const scores = new Array(k).fill(0);
		order.forEach((option, position) => {
			scores[option] = qualities[option] + (position < k / 2 ? bias : 0);
		});
		return scores;
	};

	const callerOrder = Array.from({ length: k }, (_, i) => i);
	const oneScores = scoreLayout(callerOrder);

	const totals = new Array(k).fill(0);
	for (let l = 0; l < layoutCount / 2; l++) {
		const zeros = callerOrder.filter((i) => ((i >> l) & 1) === 0);
		const ones = callerOrder.filter((i) => ((i >> l) & 1) === 1);
		// Each split and its complement, so every option spends exactly
		// half the Layouts in the favoured half.
		for (const order of [[...zeros, ...ones], [...ones, ...zeros]]) {
			const scores = scoreLayout(order);
			for (let i = 0; i < k; i++) totals[i] += scores[i];
		}
	}
	const balancedScores = totals.map((t) => t / layoutCount);

	const winner = (scores: number[]) =>
		scores.indexOf(Math.max(...scores));
	const residual = (scores: number[]) => {
		const terms = scores.map((s, i) => s - qualities[i]);
		return Math.max(...terms) - Math.min(...terms);
	};

	return {
		layouts: layoutCount,
		allOrders: factorial(k),
		oneWinner: winner(oneScores),
		balancedWinner: winner(balancedScores),
		trueBest,
		oneResidual: residual(oneScores),
		balancedResidual: residual(balancedScores),
		oneScores,
		balancedScores,
		qualities,
	};
}

const PRESETS: Record<string, { label: string; params: Params; note: string }> = {
	flipped: {
		label: "Order flips the winner",
		params: { k: 8, bias: 0.5, gap: 0.1 },
		note: "Eight options, a modest position bonus, and small quality gaps. Scoring once in the caller's order crowns an option from the favoured half. Six balanced Layouts restore the true best, out of 40,320 possible orders.",
	},
	many: {
		label: "Many options",
		params: { k: 32, bias: 0.8, gap: 0.05 },
		note: "Thirty-two options have more orders than anyone will ever score. The balanced set needs ten Layouts. Doubling the options adds one Layout, not a factorial.",
	},
	weak: {
		label: "Weak bias",
		params: { k: 8, bias: 0.05, gap: 0.2 },
		note: "When the position bonus is small against the quality gaps, even one Layout picks correctly. Order bias only bites when decisions are close, which is exactly when you wanted the scorer to be careful.",
	},
};

const EfficientJevSimulation: React.FC = () => {
	const [params, setParams] = useState<Params>(PRESETS.flipped.params);
	const [activePreset, setActivePreset] = useState<string>("flipped");
	const result = useMemo(() => simulate(params), [params]);

	const set = <K extends keyof Params>(key: K, value: Params[K]) => {
		setParams((prev) => ({ ...prev, [key]: value }));
		setActivePreset("custom");
	};
	const applyPreset = (key: string) => {
		setParams(PRESETS[key].params);
		setActivePreset(key);
	};

	const maxScore = Math.max(...result.oneScores, ...result.balancedScores);
	const bar = (label: string, scores: number[], winnerIdx: number) => (
		<div className="mb-4">
			<p className="text-[11px] font-mono text-mute mb-1">
				{label}{" "}
				<span className={winnerIdx === result.trueBest ? "text-emerald-400" : "text-rose-400"}>
					picks option {winnerIdx + 1}
					{winnerIdx === result.trueBest ? " (true best)" : `, true best is option ${result.trueBest + 1}`}
				</span>
			</p>
			<div className="flex items-end gap-[2px] h-16">
				{scores.map((s, i) => (
					<div
						key={i}
						className="flex-1 rounded-t"
						title={`Option ${i + 1}: score ${s.toFixed(2)}, true quality ${result.qualities[i].toFixed(2)}`}
						style={{
							height: `${Math.max(4, (s / maxScore) * 100)}%`,
							background:
								i === winnerIdx
									? winnerIdx === result.trueBest
										? "#5ccbeb"
										: "#ff5c4d"
									: "rgba(168, 164, 155,0.45)",
						}}
					/>
				))}
			</div>
		</div>
	);

	return (
		<div className="flex flex-col gap-4">
			<SchematicCard
				title="EFFICIENTJEV // ORDER BIAS TOY"
				status="toy: qualities and position bonus invented, paper numbers in the entry"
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
					<SchematicButton onClick={() => applyPreset("flipped")} icon={RotateCcw}>
						Reset
					</SchematicButton>
				</div>
				<p className="text-[13px] text-ink2 leading-relaxed mb-4">
					{activePreset === "custom"
						? "Custom settings. The best option sits last in the caller's order. Watch whether the winner comes from quality or from position."
						: PRESETS[activePreset].note}
				</p>
				<div className="grid grid-cols-2 md:grid-cols-4 gap-4 mb-4">
					<DataReadout label="Options (K)" value={`${params.k}`} />
					<DataReadout label="Balanced layouts" value={`${result.layouts}`} />
					<DataReadout
						label="ALL ORDERS (K!)"
						value={result.allOrders.toLocaleString("en-GB")}
					/>
					<DataReadout
						label="Residual bias spread"
						value={`${result.oneResidual.toFixed(2)} to ${result.balancedResidual.toFixed(2)}`}
					/>
				</div>
				{bar("ONE LAYOUT, CALLER'S ORDER", result.oneScores, result.oneWinner)}
				{bar(
					`Binary balanced, ${result.layouts} layouts averaged`,
					result.balancedScores,
					result.balancedWinner,
				)}
				<p className="text-[11px] font-mono text-mute">
					Each bar is an option's averaged score. The toy's position bonus is a step,
					so balanced exposure cancels it exactly. Real bias is smoother, so the paper
					claims the bias is largely reduced, not erased. In the paper, EfficientJev
					used O(log K) Layouts across 16 models and 18 benchmarks, with higher
					accuracy at 1.3 to 3.8x lower latency than prior work.
				</p>
			</SchematicCard>

			<SchematicCard title="CONTROLS" status="drag a slider instead of trusting a figure">
				<div className="grid md:grid-cols-2 gap-x-6 gap-y-4">
					<label className="flex flex-col gap-1.5">
						<span className="text-[11px] font-mono text-mute flex items-center gap-1.5">
							<ListOrdered size={12} /> Options:{" "}
							<span className="text-ink1">{params.k}</span>
						</span>
						<input
							type="range" min={2} max={5} step={1} value={Math.log2(params.k)}
							onChange={(e) => set("k", 2 ** Number(e.target.value))}
							className="w-full accent-emerald-400"
						/>
					</label>
					<label className="flex flex-col gap-1.5">
						<span className="text-[11px] font-mono text-mute flex items-center gap-1.5">
							<Scale size={12} /> Position bonus:{" "}
							<span className="text-ink1">{params.bias.toFixed(2)}</span>
						</span>
						<input
							type="range" min={0} max={1.5} step={0.05} value={params.bias}
							onChange={(e) => set("bias", Number(e.target.value))}
							className="w-full accent-emerald-400"
						/>
					</label>
					<label className="flex flex-col gap-1.5">
						<span className="text-[11px] font-mono text-mute flex items-center gap-1.5">
							<Shuffle size={12} /> Quality gap between options:{" "}
							<span className="text-ink1">{params.gap.toFixed(2)}</span>
						</span>
						<input
							type="range" min={0.02} max={0.4} step={0.01} value={params.gap}
							onChange={(e) => set("gap", Number(e.target.value))}
							className="w-full accent-emerald-400"
						/>
					</label>
				</div>
				<p className="text-[11px] font-mono text-mute mt-4">
					What to try: raise the position bonus until one Layout flips the winner, then
					raise the number of options and watch the Layout count barely move while K!
					explodes.
				</p>
			</SchematicCard>
		</div>
	);
};

export default EfficientJevSimulation;
