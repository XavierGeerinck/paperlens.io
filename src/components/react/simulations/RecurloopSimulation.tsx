import React, { useMemo, useState } from "react";
import { RotateCcw, Repeat, ArrowRightLeft, ShieldCheck, GitBranch } from "lucide-react";
import { SchematicCard, SchematicButton, DataReadout, TechBadge } from "../SketchElements";

// ---------------------------------------------------------------------------
// A toy of the mechanism, not of the network.
//
// Each token carries an identity, +1 or -1 (think: which entity this token
// refers to). The shared core is one fixed 2x2 mixing map, applied K times
// inside each token — the vertical depth loop. The horizontal loop hands the
// previous token's final state forward as feedback.
//
//   * the identity channel should finish with the sign of the current token;
//   * the history channel should finish with the sign of the previous token.
//
// Two scores measure exactly that. The conflict the paper reports is visible
// here: in single-stream mode the feedback is added to the identity channel,
// so a strong gate drowns the token itself. In two-stream mode the token
// keeps a clean channel and the feedback rides the history channel, and the
// layer fuses them — identity and history both survive.
//
// The mixing map, the gate, the rescale rule and the schedule are the toy's
// own, invented to make the conflict legible. The paper's measured numbers
// are in the entry above; nothing here claims to reproduce them.
// ---------------------------------------------------------------------------

/** Fixed token identities: +1 / -1 stand in for "entity A / entity B". */
const TOKENS = [1, -1, 1, 1, -1, -1, 1, -1];

/** Shared core: mild cross-talk between the identity and history channels. */
const M: number[][] = [
	[1.0, 0.35],
	[0.35, 1.0],
];

function tanh2(v: number[]): number[] {
	return v.map((x) => Math.tanh(x));
}

function applyCore(h: number[]): { next: number[]; pre: number[] } {
	const pre = [M[0][0] * h[0] + M[0][1] * h[1], M[1][0] * h[0] + M[1][1] * h[1]];
	return { next: tanh2(pre), pre };
}

type StreamMode = "two" | "single";
type Schedule = "every" | "periodic";

interface Params {
	loops: number;
	feedback: boolean;
	gate: number;
	rescale: boolean;
	streams: StreamMode;
	schedule: Schedule;
}

interface TokenResult {
	x: number;
	prevX: number | null;
	identity: number;
	history: number;
	identityOk: boolean;
	historyOk: boolean;
}

interface SimResult {
	tokens: TokenResult[];
	identityScore: number;
	historyScore: number;
	feedbackMag: number;
}

function simulate(p: Params): SimResult {
	const tokens: TokenResult[] = [];
	let prevPre = 0; // previous token's final pre-activation, identity channel
	let feedbackMag = 0;

	for (let t = 0; t < TOKENS.length; t++) {
		const x = TOKENS[t];
		// Gated feedback from the previous token's final state.
		// RMS-rescaled: fixed magnitude 0.8, sign preserved.
		// Raw: the pre-activation itself, which grows with loop count.
		const raw = p.feedback ? p.gate * prevPre : 0;
		const feedback = p.feedback ? (p.rescale ? (raw === 0 ? 0 : 0.8 * Math.sign(raw)) : raw) : 0;
		if (t === TOKENS.length - 1) feedbackMag = Math.abs(feedback);

		let h = [x, 0];
		let lastPre = [0, 0];
		for (let i = 0; i < p.loops; i++) {
			const inject = p.feedback && (p.schedule === "every" || i % 2 === 1);
			if (inject) {
				if (p.streams === "two") h = [h[0], h[1] + feedback];
				else h = [h[0] + feedback, h[1]];
			}
			const r = applyCore(h);
			h = r.next;
			lastPre = r.pre;
		}
		prevPre = lastPre[0];

		const prevX = t > 0 ? TOKENS[t - 1] : null;
		tokens.push({
			x,
			prevX,
			identity: h[0],
			history: h[1],
			identityOk: Math.sign(h[0]) === x,
			historyOk: prevX === null ? true : Math.sign(h[1]) === prevX,
		});
	}

	const identityScore = tokens.filter((r) => r.identityOk).length / tokens.length;
	const historyTokens = tokens.filter((r) => r.prevX !== null);
	const historyScore = historyTokens.filter((r) => r.historyOk).length / historyTokens.length;
	return { tokens, identityScore, historyScore, feedbackMag };
}

const PRESETS: Record<string, { label: string; params: Params; note: string }> = {
	standard: {
		label: "Standard",
		params: { loops: 1, feedback: false, gate: 0.7, rescale: true, streams: "two", schedule: "every" },
		note: "One pass, no feedback. Identity is perfect; nothing is carried forward.",
	},
	looped: {
		label: "Looped baseline",
		params: { loops: 4, feedback: false, gate: 0.7, rescale: true, streams: "two", schedule: "every" },
		note: "Vertical loops only. Deeper per-token compute, still no cross-token memory.",
	},
	naive: {
		label: "Naive two-axis",
		params: { loops: 4, feedback: true, gate: 1, rescale: true, streams: "single", schedule: "every" },
		note: "Both loops, one stream. The carried history fights the token — identity collapses.",
	},
	recurloop: {
		label: "Recurloop",
		params: { loops: 4, feedback: true, gate: 0.7, rescale: true, streams: "two", schedule: "periodic" },
		note: "Both loops, two streams, rescaled feedback on a periodic schedule. Both scores stay high.",
	},
};

const Bar: React.FC<{ label: string; value: number; color: string }> = ({ label, value, color }) => (
	<div>
		<div className="flex items-baseline justify-between mb-1">
			<span className="text-[11px] font-mono text-mute">{label}</span>
			<span className="text-sm font-mono text-ink1 tabular-nums">{Math.round(value * 100)}%</span>
		</div>
		<div className="h-2 rounded bg-bg2 overflow-hidden">
			<div className="h-full rounded transition-all" style={{ width: `${value * 100}%`, background: color }} />
		</div>
	</div>
);

const RecurloopSimulation: React.FC = () => {
	const [params, setParams] = useState<Params>(PRESETS.recurloop.params);
	const [activePreset, setActivePreset] = useState<string>("recurloop");
	const result = useMemo(() => simulate(params), [params]);

	const set = <K extends keyof Params>(key: K, value: Params[K]) => {
		setParams((p) => ({ ...p, [key]: value }));
		setActivePreset("custom");
	};

	const applyPreset = (key: string) => {
		setParams(PRESETS[key].params);
		setActivePreset(key);
	};

	return (
		<div className="flex flex-col gap-4">
			<SchematicCard title="RECURLOOP // TWO-AXIS SUPERPOSITION TOY" status="toy — dynamics invented, paper numbers in the entry">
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
					<SchematicButton
						onClick={() => applyPreset("recurloop")}
						icon={RotateCcw}
					>
						Reset
					</SchematicButton>
				</div>

				<p className="text-[13px] text-ink2 leading-relaxed mb-4">
					{activePreset === "custom"
						? "Custom settings. Move the sliders and watch the two scores — identity is whether each token still reads as itself, history is whether the previous token survives the carry."
						: PRESETS[activePreset].note}
				</p>

				<div className="grid grid-cols-2 md:grid-cols-4 gap-4 mb-4">
					<DataReadout label="IDENTITY KEPT" value={`${Math.round(result.identityScore * 100)}% of tokens`} />
					<DataReadout label="HISTORY KEPT" value={`${Math.round(result.historyScore * 100)}% of tokens`} />
					<DataReadout label="DEPTH LOOPS / TOKEN" value={`${params.loops} passes`} />
					<DataReadout label="FEEDBACK MAGNITUDE" value={params.feedback ? result.feedbackMag.toFixed(2) : "off"} />
				</div>

				<div className="flex flex-col gap-3 mb-4">
					<Bar label="Identity preserved (token still reads as itself)" value={result.identityScore} color="var(--mint)" />
					<Bar label="History preserved (previous token survives the carry)" value={result.historyScore} color="var(--aqua)" />
				</div>

				<div className="border border-bg2 rounded bg-bg0h p-3 overflow-x-auto">
					<div className="min-w-[560px]">
						<div className="grid grid-cols-9 gap-1 text-[10.5px] font-mono text-mute mb-1">
							<span>token</span>
							{result.tokens.map((r, i) => (
								<span key={i} className="text-center">
									t{i + 1} {r.x > 0 ? "A" : "B"}
								</span>
							))}
						</div>
						<div className="grid grid-cols-9 gap-1 text-[11px] font-mono mb-1">
							<span className="text-mute">identity</span>
							{result.tokens.map((r, i) => (
								<span
									key={i}
									className="text-center rounded px-1 py-0.5"
									style={{
										background: r.identityOk ? "rgba(52, 211, 153, 0.15)" : "rgba(244, 114, 182, 0.18)",
										color: r.identityOk ? "var(--mint)" : "var(--rose)",
									}}
								>
									{r.identity >= 0 ? "+" : "−"}
									{Math.abs(r.identity).toFixed(2)}
								</span>
							))}
						</div>
						<div className="grid grid-cols-9 gap-1 text-[11px] font-mono">
							<span className="text-mute">history</span>
							{result.tokens.map((r, i) => (
								<span
									key={i}
									className="text-center rounded px-1 py-0.5"
									style={{
										background:
											r.prevX === null
												? "transparent"
												: r.historyOk
													? "rgba(56, 189, 248, 0.15)"
													: "rgba(244, 114, 182, 0.18)",
										color: r.prevX === null ? "var(--ink4)" : r.historyOk ? "var(--aqua)" : "var(--rose)",
									}}
								>
									{r.prevX === null ? "—" : `${r.history >= 0 ? "+" : "−"}${Math.abs(r.history).toFixed(2)}`}
								</span>
							))}
						</div>
					</div>
					<p className="text-[11px] font-mono text-mute mt-2">
						Green/blue = channel kept the right sign; pink = the sign flipped. Watch the identity row collapse
						when you pick the naive single-stream preset.
					</p>
				</div>
			</SchematicCard>

			<SchematicCard title="CONTROLS" status="drag a slider instead of trusting a figure">
				<div className="grid md:grid-cols-2 gap-x-6 gap-y-4">
					<label className="flex flex-col gap-1.5">
						<span className="text-[11px] font-mono text-mute flex items-center gap-1.5">
							<Repeat size={12} /> Depth loops per token — <span className="text-ink1">{params.loops}</span>
						</span>
						<input
							type="range"
							min={1}
							max={8}
							step={1}
							value={params.loops}
							onChange={(e) => set("loops", Number(e.target.value))}
							className="w-full accent-emerald-400"
						/>
					</label>

					<label className="flex flex-col gap-1.5">
						<span className="text-[11px] font-mono text-mute flex items-center gap-1.5">
							<ArrowRightLeft size={12} /> Gate strength — <span className="text-ink1">{params.gate.toFixed(2)}</span>
						</span>
						<input
							type="range"
							min={0}
							max={1}
							step={0.05}
							value={params.gate}
							disabled={!params.feedback}
							onChange={(e) => set("gate", Number(e.target.value))}
							className="w-full accent-emerald-400"
						/>
					</label>

					<div className="flex flex-wrap gap-2">
						<SchematicButton onClick={() => set("feedback", !params.feedback)}>
							Feedback {params.feedback ? "on" : "off"}
						</SchematicButton>
						<SchematicButton onClick={() => set("rescale", !params.rescale)} disabled={!params.feedback}>
							<ShieldCheck size={12} /> RMS rescale {params.rescale ? "on" : "off"}
						</SchematicButton>
					</div>

					<div className="flex flex-wrap gap-2">
						<SchematicButton
							onClick={() => set("streams", "two")}
							className={params.streams === "two" ? "border-mint-400 text-mint-400" : ""}
						>
							<GitBranch size={12} /> Two-stream
						</SchematicButton>
						<SchematicButton
							onClick={() => set("streams", "single")}
							className={params.streams === "single" ? "border-mint-400 text-mint-400" : ""}
						>
							Single-stream
						</SchematicButton>
						<SchematicButton
							onClick={() => set("schedule", params.schedule === "every" ? "periodic" : "every")}
							disabled={!params.feedback}
						>
							Schedule: {params.schedule === "every" ? "every pass" : "every 2nd pass"}
						</SchematicButton>
					</div>
				</div>

				<div className="mt-4 flex flex-wrap gap-2">
					<TechBadge label="vertical: shared core, K passes / token" />
					<TechBadge label="horizontal: final state → next token" color="text-sky-400" />
					<TechBadge label="gate × RMS rescale on the feedback" color="text-amber-400" />
				</div>
			</SchematicCard>

			<div className="text-[12px] leading-relaxed text-ink3">
				<p className="font-mono font-semibold text-ink2 mb-1">What to try</p>
				<p>
					1. Start on <b className="text-ink1">Naive two-axis</b>, then switch to <b className="text-ink1">Recurloop</b> — same
					loops, same gate, only the streams and schedule change. 2. With feedback on, push the gate to 1.0 in
					single-stream mode and watch identity collapse; flip to two-stream and it recovers. 3. Turn RMS rescale
					off and raise the loop count — the raw feedback grows with the passes and the history channel saturates.
				</p>
			</div>
		</div>
	);
};

export default RecurloopSimulation;
