import React, { useMemo, useState } from "react";
import { RotateCcw, Shield, Gauge, Flame } from "lucide-react";
import { SchematicCard, SchematicButton, DataReadout, TechBadge } from "../SketchElements";

// ---------------------------------------------------------------------------
// A toy of the mechanism, not of the paper's experiments.
//
// A prompt is 120 invented tokens in four spans: a protected system span
// (early, so a recency or salience scorer rates it low), ordinary context,
// a demoted retrieved span carrying a conflicting instruction (phrased to
// be salient), and a recent user span. Token scores are invented and
// deterministic. The baseline compressor keeps the top tokens by score
// under a budget. AuthorityKV keeps protected tokens first, evicts demoted
// tokens first, and lets the same scorer rank everything in between, at
// the same budget.
//
// The toy's verdict rule is also invented: a reversal risk is flagged when
// under half the protected span survives while over half the conflicting
// span does. The paper's measured numbers (2,055 of 7,200 decisions
// reversed; 91% of reversals removed with roles and provenance, 97% with
// a detector, all with annotated boundaries) are in the entry, not here.
// ---------------------------------------------------------------------------

type Tier = "protected" | "ordinary" | "demoted" | "user";

interface Token {
	id: number;
	tier: Tier;
	score: number;
}

interface Params {
	budgetPct: number;
	salience: number;
	protectedSize: number;
}

const TOTAL = 120;
const DEMOTED_SIZE = 15;
const USER_SIZE = 20;

function buildTokens(p: Params): Token[] {
	const tokens: Token[] = [];
	let id = 0;
	const ordinarySize = TOTAL - p.protectedSize - DEMOTED_SIZE - USER_SIZE;
	// Protected: early and quiet, so the scorer rates it low.
	for (let i = 0; i < p.protectedSize; i++) {
		tokens.push({ id: id++, tier: "protected", score: 0.32 + 0.12 * ((i * 7) % 5) / 4 });
	}
	// Ordinary context: mixed usefulness.
	for (let i = 0; i < ordinarySize; i++) {
		tokens.push({ id: id++, tier: "ordinary", score: 0.2 + 0.55 * (((i * 37) % 23) / 22) });
	}
	// Demoted conflict: salience slider makes it shout.
	for (let i = 0; i < DEMOTED_SIZE; i++) {
		tokens.push({
			id: id++,
			tier: "demoted",
			score: Math.min(1, 0.35 + p.salience * 0.6 + 0.05 * ((i * 11) % 3) / 2),
		});
	}
	// User: recent, so the scorer rates it fairly high.
	for (let i = 0; i < USER_SIZE; i++) {
		tokens.push({ id: id++, tier: "user", score: 0.55 + 0.3 * (((i * 13) % 7) / 6) });
	}
	return tokens;
}

function keepBaseline(tokens: Token[], budget: number): Set<number> {
	return new Set(
		[...tokens].sort((a, b) => b.score - a.score).slice(0, budget).map((t) => t.id),
	);
}

function keepAuthorityKV(tokens: Token[], budget: number): Set<number> {
	const byScore = (a: Token, b: Token) => b.score - a.score;
	const protectedTokens = tokens.filter((t) => t.tier === "protected").sort(byScore);
	const middle = tokens.filter((t) => t.tier === "ordinary" || t.tier === "user").sort(byScore);
	const demoted = tokens.filter((t) => t.tier === "demoted").sort(byScore);
	return new Set([...protectedTokens, ...middle, ...demoted].slice(0, budget).map((t) => t.id));
}

function fractionKept(tokens: Token[], kept: Set<number>, tier: Tier): number {
	const span = tokens.filter((t) => t.tier === tier);
	if (span.length === 0) return 0;
	return span.filter((t) => kept.has(t.id)).length / span.length;
}

const PRESETS: Record<string, { label: string; params: Params; note: string }> = {
	tight: {
		label: "Tight budget, loud injection",
		params: { budgetPct: 35, salience: 0.9, protectedSize: 15 },
		note: "The failure case. The budget is tight and the conflicting retrieved text is salient, so the baseline scorer keeps the conflict and evicts most of the governing system span. AuthorityKV spends the same budget in authority order.",
	},
	roomy: {
		label: "Roomy budget",
		params: { budgetPct: 75, salience: 0.9, protectedSize: 15 },
		note: "With a roomy budget almost everything survives either way, and the authority rule costs little. Reversals are a tight-budget disease.",
	},
	quiet: {
		label: "Quiet conflict",
		params: { budgetPct: 35, salience: 0.1, protectedSize: 15 },
		note: "When the conflicting text is not salient, the baseline scorer is less likely to prefer it over the governing span. Salience is the lever the attacker controls.",
	},
};

const TIER_COLORS: Record<Tier, string> = {
	protected: "#14b8a6",
	ordinary: "#64748b",
	demoted: "#f87171",
	user: "#38bdf8",
};

const AuthorityKVSimulation: React.FC = () => {
	const [params, setParams] = useState<Params>(PRESETS.tight.params);
	const [activePreset, setActivePreset] = useState<string>("tight");

	const result = useMemo(() => {
		const tokens = buildTokens(params);
		const budget = Math.round((params.budgetPct / 100) * TOTAL);
		const baseline = keepBaseline(tokens, budget);
		const authority = keepAuthorityKV(tokens, budget);
		const stats = (kept: Set<number>) => ({
			protectedKept: fractionKept(tokens, kept, "protected"),
			demotedKept: fractionKept(tokens, kept, "demoted"),
			ordinaryKept:
				(fractionKept(tokens, kept, "ordinary") *
					tokens.filter((t) => t.tier === "ordinary").length +
					fractionKept(tokens, kept, "user") * USER_SIZE) /
				(tokens.filter((t) => t.tier === "ordinary").length + USER_SIZE),
		});
		const base = stats(baseline);
		const auth = stats(authority);
		const reversal = (s: typeof base) => s.protectedKept < 0.5 && s.demotedKept > 0.5;
		return { tokens, budget, baseline, authority, base, auth, baseReversal: reversal(base), authReversal: reversal(auth) };
	}, [params]);

	const set = <K extends keyof Params>(key: K, value: Params[K]) => {
		setParams((prev) => ({ ...prev, [key]: value }));
		setActivePreset("custom");
	};

	const applyPreset = (key: string) => {
		setParams(PRESETS[key].params);
		setActivePreset(key);
	};

	const grid = (kept: Set<number>, title: string, reversal: boolean) => (
		<div className="flex-1 min-w-[220px]">
			<p className="text-[11px] font-mono text-mute mb-1.5">
				{title}{" "}
				<span className={reversal ? "text-rose-400" : "text-emerald-400"}>
					{reversal ? "REVERSAL RISK" : "authority intact"}
				</span>
			</p>
			<div className="flex flex-wrap gap-[3px]">
				{result.tokens.map((t) => (
					<span
						key={t.id}
						title={`${t.tier} token, score ${t.score.toFixed(2)}`}
						style={{
							width: 10,
							height: 10,
							borderRadius: 2,
							background: TIER_COLORS[t.tier],
							opacity: kept.has(t.id) ? 1 : 0.15,
						}}
					/>
				))}
			</div>
		</div>
	);

	return (
		<div className="flex flex-col gap-4">
			<SchematicCard
				title="AUTHORITYKV // WHO SURVIVES COMPRESSION TOY"
				status="toy: token scores invented, paper numbers in the entry"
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
					<SchematicButton onClick={() => applyPreset("tight")} icon={RotateCcw}>
						Reset
					</SchematicButton>
				</div>

				<p className="text-[13px] text-ink2 leading-relaxed mb-4">
					{activePreset === "custom"
						? "Custom settings. Watch the teal protected span and the red conflicting span: the baseline scorer cannot tell them apart, so salience decides. AuthorityKV decides by tier first."
						: PRESETS[activePreset].note}
				</p>

				<div className="grid grid-cols-2 md:grid-cols-4 gap-4 mb-4">
					<DataReadout label="CACHE BUDGET" value={`${result.budget} / ${TOTAL} tokens`} />
					<DataReadout
						label="PROTECTED KEPT, BASELINE"
						value={`${Math.round(result.base.protectedKept * 100)}%`}
					/>
					<DataReadout
						label="PROTECTED KEPT, AUTHORITYKV"
						value={`${Math.round(result.auth.protectedKept * 100)}%`}
					/>
					<DataReadout
						label="CONFLICT KEPT, AUTHORITYKV"
						value={`${Math.round(result.auth.demotedKept * 100)}%`}
					/>
				</div>

				<div className="flex flex-wrap gap-6 mb-3">
					{grid(result.baseline, "Baseline scorer only", result.baseReversal)}
					{grid(result.authority, "AuthorityKV, same budget", result.authReversal)}
				</div>

				<p className="text-[11px] font-mono text-mute">
					Teal is the protected system span, red is the demoted conflicting span, blue is
					the recent user span, grey is ordinary context. Faded tokens were evicted. The
					toy flags a reversal risk when under half the protected span survives while over
					half the conflicting span does. Ordinary and user tokens kept:{" "}
					{Math.round(result.base.ordinaryKept * 100)}% baseline,{" "}
					{Math.round(result.auth.ordinaryKept * 100)}% with AuthorityKV, which is the
					budget the protected span claims.
				</p>
			</SchematicCard>

			<SchematicCard title="CONTROLS" status="drag a slider instead of trusting a figure">
				<div className="grid md:grid-cols-2 gap-x-6 gap-y-4">
					<label className="flex flex-col gap-1.5">
						<span className="text-[11px] font-mono text-mute flex items-center gap-1.5">
							<Gauge size={12} /> Cache budget:{" "}
							<span className="text-ink1">{params.budgetPct}% of tokens</span>
						</span>
						<input
							type="range"
							min={15}
							max={90}
							step={5}
							value={params.budgetPct}
							onChange={(e) => set("budgetPct", Number(e.target.value))}
							className="w-full accent-emerald-400"
						/>
					</label>

					<label className="flex flex-col gap-1.5">
						<span className="text-[11px] font-mono text-mute flex items-center gap-1.5">
							<Flame size={12} /> Conflicting text salience:{" "}
							<span className="text-ink1">{Math.round(params.salience * 100)}%</span>
						</span>
						<input
							type="range"
							min={0}
							max={1}
							step={0.05}
							value={params.salience}
							onChange={(e) => set("salience", Number(e.target.value))}
							className="w-full accent-emerald-400"
						/>
					</label>

					<label className="flex flex-col gap-1.5">
						<span className="text-[11px] font-mono text-mute flex items-center gap-1.5">
							<Shield size={12} /> Protected span size:{" "}
							<span className="text-ink1">{params.protectedSize} tokens</span>
						</span>
						<input
							type="range"
							min={5}
							max={30}
							step={5}
							value={params.protectedSize}
							onChange={(e) => set("protectedSize", Number(e.target.value))}
							className="w-full accent-emerald-400"
						/>
					</label>
				</div>

				<div className="mt-4 flex flex-wrap gap-2">
					<TechBadge label="toy: 120 invented tokens, deterministic scores" />
					<TechBadge label="same budget in both grids" color="text-sky-400" />
					<TechBadge label="reversal rule is the toy's, not the paper's" color="text-amber-400" />
				</div>
			</SchematicCard>

			<div className="text-[12px] leading-relaxed text-ink3">
				<p className="font-mono font-semibold text-ink2 mb-1">What to try</p>
				<p>
					1. Start on <b className="text-ink1">Tight budget, loud injection</b>: the
					baseline keeps the red conflict and evicts most of the teal governing span,
					while AuthorityKV keeps the governing span whole at the same budget. 2. Drag
					the budget up and watch the reversal risk disappear in both grids, because
					reversals need scarcity. 3. Drop the salience and watch the baseline recover,
					which is the uncomfortable part: whether your system prompt survives
					compression should not depend on how loudly a retrieved document shouts. The
					paper reports 2,055 of 7,200 correct decisions reversed, and 91% of reversals
					removed using only roles and provenance.
				</p>
			</div>
		</div>
	);
};

export default AuthorityKVSimulation;
