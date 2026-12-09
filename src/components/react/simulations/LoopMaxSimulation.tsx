import React, { useMemo, useState } from "react";
import { RotateCcw, Layers, Zap, Gauge, GitBranch } from "lucide-react";
import { SchematicCard, SchematicButton, DataReadout, TechBadge } from "../SketchElements";

// ---------------------------------------------------------------------------
// A toy of the mechanism, not of the network.
//
// A looped transformer runs L loops per token. The LoopMax toy drafts at a
// shallow depth d < L, proposes blocks of B tokens, and verifies K blocks in
// one full-depth pass. Each drafted token agrees with the full-depth target
// with probability p; the accepted prefix is the run of consecutive
// agreements, capped at the block size, plus one correction token from the
// verification pass.
//
// Cost is counted in full-depth passes: drafting a block costs B * d / L,
// and one verification pass costs 1. The baseline is plain autoregressive
// decoding at 1 token per full-depth pass, speedup 1.00x by definition.
//
// Two simplifications are the toy's own, invented to make the tradeoff
// legible. First, the agreement probability p is a slider, not a function
// of the depth gap; in a real model the two are coupled. Second, the toy
// charges the draft its full shallow-pass price, while the paper's drafter
// reuses the target's final-loop prefix KV cache, so real drafting is
// cheaper than this toy charges. That is why the paper reports 9.9x and
// this toy tops out lower. The shape is the point: acceptance length is
// the lever, and drafting too deep wastes it.
// ---------------------------------------------------------------------------

interface Params {
	loops: number;
	draftDepth: number;
	blockSize: number;
	blocksPerPass: number;
	agreement: number;
}

interface SimResult {
	accepted: number;
	tokensPerRound: number;
	draftCost: number;
	costPerRound: number;
	speedup: number;
	acceptanceFraction: number;
}

/** E[# initial consecutive agreements], capped at the block size. */
function expectedAccepted(p: number, B: number): number {
	let s = 0;
	for (let k = 1; k <= B; k++) s += Math.pow(p, k);
	return s;
}

function simulate(p: Params): SimResult {
	const accepted = expectedAccepted(p.agreement, p.blockSize);
	const tokensPerRound = p.blocksPerPass * (accepted + 1);
	const draftCost = (p.blocksPerPass * p.blockSize * p.draftDepth) / p.loops;
	const costPerRound = draftCost + 1;
	const speedup = tokensPerRound / costPerRound;
	return {
		accepted,
		tokensPerRound,
		draftCost,
		costPerRound,
		speedup,
		acceptanceFraction: accepted / p.blockSize,
	};
}

/** Deterministic PRNG so the example block is stable for a given setting. */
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

interface BlockToken {
	status: "accepted" | "rejected" | "unreached" | "correction";
}

/** One example block: run of agreements, then the first disagreement. */
function exampleBlock(p: Params): BlockToken[] {
	const seed =
		p.loops * 7919 + p.draftDepth * 104729 + p.blockSize * 1299709 + Math.round(p.agreement * 1000) * 31;
	const rng = mulberry32(seed);
	const tokens: BlockToken[] = [];
	let stopped = false;
	for (let i = 0; i < p.blockSize; i++) {
		if (stopped) {
			tokens.push({ status: "unreached" });
		} else if (rng() < p.agreement) {
			tokens.push({ status: "accepted" });
		} else {
			tokens.push({ status: "rejected" });
			stopped = true;
		}
	}
	tokens.push({ status: "correction" });
	return tokens;
}

const PRESETS: Record<string, { label: string; params: Params; note: string }> = {
	loopmax: {
		label: "LoopMax",
		params: { loops: 32, draftDepth: 8, blockSize: 16, blocksPerPass: 3, agreement: 0.95 },
		note: "Shallow draft, high agreement, three blocks per full-depth pass. The accepted prefix is long and the expensive pass is amortized.",
	},
	shallow: {
		label: "Too shallow",
		params: { loops: 32, draftDepth: 2, blockSize: 16, blocksPerPass: 3, agreement: 0.6 },
		note: "Drafting costs almost nothing, but the shallow pass rarely agrees with the full-depth target, so each block ends after a token or two.",
	},
	deep: {
		label: "Too deep",
		params: { loops: 32, draftDepth: 24, blockSize: 16, blocksPerPass: 3, agreement: 0.98 },
		note: "Near-perfect agreement, but drafting costs almost a full pass per token. The speedup collapses toward 1x.",
	},
	single: {
		label: "One block per pass",
		params: { loops: 32, draftDepth: 8, blockSize: 16, blocksPerPass: 1, agreement: 0.95 },
		note: "Standard speculative decoding: one block per full-depth pass. The extra blocks are what verification across depths buys.",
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

const tokenStyle = (status: BlockToken["status"]): React.CSSProperties => {
	switch (status) {
		case "accepted":
			return { background: "rgba(52, 211, 153, 0.15)", color: "var(--mint)" };
		case "rejected":
			return { background: "rgba(244, 114, 182, 0.18)", color: "var(--rose)" };
		case "correction":
			return { background: "rgba(56, 189, 248, 0.15)", color: "var(--aqua)" };
		default:
			return { background: "transparent", color: "var(--ink4)" };
	}
};

const LoopMaxSimulation: React.FC = () => {
	const [params, setParams] = useState<Params>(PRESETS.loopmax.params);
	const [activePreset, setActivePreset] = useState<string>("loopmax");
	const result = useMemo(() => simulate(params), [params]);
	const block = useMemo(() => exampleBlock(params), [params]);

	const set = <K extends keyof Params>(key: K, value: Params[K]) => {
		setParams((prev) => {
			const next = { ...prev, [key]: value };
			if (key === "loops" && next.draftDepth >= next.loops) {
				next.draftDepth = next.loops - 1;
			}
			return next;
		});
		setActivePreset("custom");
	};

	const applyPreset = (key: string) => {
		setParams(PRESETS[key].params);
		setActivePreset(key);
	};

	return (
		<div className="flex flex-col gap-4">
			<SchematicCard title="LOOPMAX // SHALLOW DRAFT, DEEP VERIFY TOY" status="toy: cost model invented, paper numbers in the entry">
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
					<SchematicButton onClick={() => applyPreset("loopmax")} icon={RotateCcw}>
						Reset
					</SchematicButton>
				</div>

				<p className="text-[13px] text-ink2 leading-relaxed mb-4">
					{activePreset === "custom"
						? "Custom settings. The accepted prefix is the lever: move the sliders and watch how long it gets, and what that does to the speedup."
						: PRESETS[activePreset].note}
				</p>

				<div className="grid grid-cols-2 md:grid-cols-4 gap-4 mb-4">
					<DataReadout label="MEAN ACCEPTED / BLOCK" value={`${result.accepted.toFixed(1)} tokens`} />
					<DataReadout label="TOKENS / FULL-DEPTH PASS" value={`${result.tokensPerRound.toFixed(1)} tokens`} />
					<DataReadout label="SPEEDUP VS AUTOREGRESSIVE" value={`${result.speedup.toFixed(2)}x`} />
					<DataReadout label="DRAFT SHARE OF COST" value={`${Math.round((result.draftCost / result.costPerRound) * 100)}%`} />
				</div>

				<div className="flex flex-col gap-3 mb-4">
					<Bar
						label="Accepted prefix vs block size (longer is better)"
						value={result.acceptanceFraction}
						display={`${result.accepted.toFixed(1)} of ${params.blockSize} tokens`}
						color="var(--mint)"
					/>
					<Bar
						label="Speedup vs autoregressive, capped at 5x for scale"
						value={result.speedup / 5}
						display={`${result.speedup.toFixed(2)}x (baseline 1.00x)`}
						color="var(--aqua)"
					/>
				</div>

				<div className="border border-bg2 rounded bg-bg0h p-3 overflow-x-auto">
					<div className="min-w-[560px]">
						<div className="flex flex-wrap gap-1">
							{block.map((t, i) => (
								<span
									key={i}
									className="text-center rounded px-2 py-1 text-[11px] font-mono"
									style={tokenStyle(t.status)}
								>
									{t.status === "correction" ? "fix" : `t${i + 1}`}
								</span>
							))}
						</div>
					</div>
					<p className="text-[11px] font-mono text-mute mt-2">
						One example block, drawn from your agreement setting. Green = the full-depth target accepted the
						draft token; pink = first disagreement, the prefix ends here; grey = never reached; blue fix = the
						correction token the verification pass supplies.
					</p>
				</div>
			</SchematicCard>

			<SchematicCard title="CONTROLS" status="drag a slider instead of trusting a figure">
				<div className="grid md:grid-cols-2 gap-x-6 gap-y-4">
					<label className="flex flex-col gap-1.5">
						<span className="text-[11px] font-mono text-mute flex items-center gap-1.5">
							<Layers size={12} /> Full depth (loops per token): <span className="text-ink1">{params.loops}</span>
						</span>
						<input
							type="range"
							min={8}
							max={32}
							step={1}
							value={params.loops}
							onChange={(e) => set("loops", Number(e.target.value))}
							className="w-full accent-emerald-400"
						/>
					</label>

					<label className="flex flex-col gap-1.5">
						<span className="text-[11px] font-mono text-mute flex items-center gap-1.5">
							<Gauge size={12} /> Draft depth (shallow loops): <span className="text-ink1">{params.draftDepth}</span>
						</span>
						<input
							type="range"
							min={1}
							max={params.loops - 1}
							step={1}
							value={params.draftDepth}
							onChange={(e) => set("draftDepth", Number(e.target.value))}
							className="w-full accent-emerald-400"
						/>
					</label>

					<label className="flex flex-col gap-1.5">
						<span className="text-[11px] font-mono text-mute flex items-center gap-1.5">
							<GitBranch size={12} /> Tokens per block: <span className="text-ink1">{params.blockSize}</span>
						</span>
						<input
							type="range"
							min={4}
							max={32}
							step={1}
							value={params.blockSize}
							onChange={(e) => set("blockSize", Number(e.target.value))}
							className="w-full accent-emerald-400"
						/>
					</label>

					<label className="flex flex-col gap-1.5">
						<span className="text-[11px] font-mono text-mute flex items-center gap-1.5">
							<Zap size={12} /> Blocks per full-depth pass: <span className="text-ink1">{params.blocksPerPass}</span>
						</span>
						<input
							type="range"
							min={1}
							max={4}
							step={1}
							value={params.blocksPerPass}
							onChange={(e) => set("blocksPerPass", Number(e.target.value))}
							className="w-full accent-emerald-400"
						/>
					</label>

					<label className="flex flex-col gap-1.5 md:col-span-2">
						<span className="text-[11px] font-mono text-mute flex items-center gap-1.5">
							<Gauge size={12} /> Draft agreement (how often a shallow token matches the full-depth target):{" "}
							<span className="text-ink1">{Math.round(params.agreement * 100)}%</span>
						</span>
						<input
							type="range"
							min={0.5}
							max={0.99}
							step={0.01}
							value={params.agreement}
							onChange={(e) => set("agreement", Number(e.target.value))}
							className="w-full accent-emerald-400"
						/>
					</label>
				</div>

				<div className="mt-4 flex flex-wrap gap-2">
					<TechBadge label="draft: target weights, d loops, KV cache reused" />
					<TechBadge label="verify: one full-depth pass, K blocks" color="text-sky-400" />
					<TechBadge label="payoff: accepted prefix + correction token" color="text-amber-400" />
				</div>
			</SchematicCard>

			<div className="text-[12px] leading-relaxed text-ink3">
				<p className="font-mono font-semibold text-ink2 mb-1">What to try</p>
				<p>
					1. Start on <b className="text-ink1">Too shallow</b>, then switch to <b className="text-ink1">LoopMax</b>,
					same blocks, higher agreement, and the accepted prefix stretches. 2. Drop blocks per pass from 3 to 1
					and watch tokens per full-depth pass fall: that is what verification across depths buys. 3. Push draft
					depth to 24 and watch the speedup collapse even though agreement is near-perfect: drafting costs
					almost a full pass. The paper reports 9.9x; this toy tops out lower because it charges the draft its
					full shallow-pass price, while the paper&apos;s drafter reuses the target&apos;s final-loop KV cache.
				</p>
			</div>
		</div>
	);
};

export default LoopMaxSimulation;
