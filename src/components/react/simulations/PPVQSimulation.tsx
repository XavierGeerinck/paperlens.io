import React, { useMemo, useState } from "react";
import { RotateCcw, Magnet, Gauge } from "lucide-react";
import { SchematicCard, SchematicButton, DataReadout } from "../SketchElements";

// ---------------------------------------------------------------------------
// A toy of the PPVQ gradient routing, not a tokenizer.
//
// The paper (arXiv:2612.21769) passes the reconstruction gradient to every
// code through a Gaussian kernel on its distance to the encoder feature.
// The gradient pulls a code toward the feature when selecting that code
// would lower the loss and pushes it away otherwise, replacing the
// auxiliary codebook and commitment losses. On ImageNet 256x256, swapping
// only the quantizer of FVQ and IBQ lowers rFID at every codebook size
// tested, and joint GEAR training lowers gFID by 18 to 30% relative to IBQ.
//
// This toy places illustrative codes around one encoder feature. Each code
// has an invented reconstruction quality (its angle against an invented
// ideal direction), labelled as invented. Kernel weights are exact:
// w = exp(-d^2 / (2 sigma^2)), normalised. A code is pulled when its
// quality beats the kernel-weighted average quality, pushed when it does
// not, with step size scaled by its weight. The auxiliary-loss mode moves
// only the nearest code, toward the feature, whatever its quality.
// ---------------------------------------------------------------------------

interface Code {
	x: number;
	y: number;
	quality: number; // invented, in [-1, 1], higher reconstructs better
}

const CODES: Code[] = (() => {
	const codes: Code[] = [];
	const ideal = 0.6; // invented ideal direction, radians
	let seed = 7;
	const rand = () => {
		seed = (seed * 16807) % 2147483647;
		return seed / 2147483647;
	};
	for (let row = 0; row < 4; row++) {
		for (let col = 0; col < 6; col++) {
			const x = -2.5 + col + (rand() - 0.5) * 0.5;
			const y = -1.8 + row * 1.2 + (rand() - 0.5) * 0.5;
			const angle = Math.atan2(y, x);
			codes.push({ x, y, quality: Math.cos(angle - ideal) });
		}
	}
	return codes;
})();

interface Params {
	sigma: number; // Gaussian kernel width
	step: number; // update step size
	featureX: number;
	featureY: number;
	mode: "ppvq" | "auxiliary";
}

interface MovedCode extends Code {
	weight: number; // normalised kernel weight, PPVQ mode
	pulled: boolean;
	nextX: number;
	nextY: number;
	nearest: boolean;
}

function simulate(p: Params): { codes: MovedCode[]; pulled: number; pushed: number; hearing: number } {
	const raw = CODES.map((c) => {
		const d2 = (c.x - p.featureX) ** 2 + (c.y - p.featureY) ** 2;
		return Math.exp(-d2 / (2 * p.sigma * p.sigma));
	});
	const total = raw.reduce((a, b) => a + b, 0);
	const weights = raw.map((w) => w / total);
	const avgQuality = CODES.reduce((sum, c, i) => sum + weights[i] * c.quality, 0);
	let nearestIdx = 0;
	CODES.forEach((c, i) => {
		const d = (c.x - p.featureX) ** 2 + (c.y - p.featureY) ** 2;
		const best = (CODES[nearestIdx].x - p.featureX) ** 2 + (CODES[nearestIdx].y - p.featureY) ** 2;
		if (d < best) nearestIdx = i;
	});
	let pulled = 0;
	let pushed = 0;
	let hearing = 0;
	const codes = CODES.map((c, i) => {
		const dx = p.featureX - c.x;
		const dy = p.featureY - c.y;
		const dist = Math.max(0.001, Math.hypot(dx, dy));
		let move = 0;
		let isPulled = false;
		if (p.mode === "ppvq") {
			isPulled = c.quality > avgQuality;
			// Pull toward the feature, push away, scaled by kernel weight
			// and by how far the code sits from the weighted average.
			move = p.step * weights[i] * CODES.length * (c.quality - avgQuality);
			if (weights[i] > 0.001) hearing++;
			if (isPulled) pulled++;
			else pushed++;
		} else {
			// Auxiliary losses: only the chosen code moves, toward the
			// feature, regardless of whether that helps reconstruction.
			isPulled = i === nearestIdx;
			move = i === nearestIdx ? p.step * 0.5 : 0;
			if (i === nearestIdx) {
				pulled++;
				hearing = 1;
			}
		}
		return {
			...c,
			weight: weights[i],
			pulled: isPulled,
			nextX: c.x + (dx / dist) * move,
			nextY: c.y + (dy / dist) * move,
			nearest: i === nearestIdx,
		};
	});
	return { codes, pulled, pushed, hearing };
}

const PRESETS: Record<string, { label: string; params: Params; note: string }> = {
	ppvq: {
		label: "PPVQ: every code hears",
		params: { sigma: 1.4, step: 0.35, featureX: 0, featureY: 0, mode: "ppvq" },
		note: "Green codes reconstruct better than the kernel-weighted average, so the reconstruction gradient pulls them toward the feature. Red codes would raise the loss, so it pushes them away. Every code receives a signed signal, which is how the paper keeps every code in use without auxiliary losses.",
	},
	auxiliary: {
		label: "Auxiliary losses: winner only",
		params: { sigma: 1.4, step: 0.35, featureX: 0, featureY: 0, mode: "auxiliary" },
		note: "The old routing. Only the nearest code moves, toward the feature, whatever its reconstruction quality. The authors find the codebook loss gradient poorly aligned with reconstruction and the commitment loss opposing it for most encoder features. Proximity is not usefulness.",
	},
	narrow: {
		label: "Kernel too narrow",
		params: { sigma: 0.45, step: 0.35, featureX: 0, featureY: 0, mode: "ppvq" },
		note: "The boundary. Shrink the kernel and distant codes hear almost nothing, so training collapses back toward winner-only. Kernel width is the new design choice that replaces weighting two proxy losses.",
	},
	wide: {
		label: "Kernel too wide",
		params: { sigma: 3.2, step: 0.35, featureX: 0, featureY: 0, mode: "ppvq" },
		note: "The other boundary. A very wide kernel drags codes by features they will never serve, and the pull-push sign carries less local information. The paper's measured claim stays in the entry: 18 to 30% lower gFID than IBQ under joint GEAR training.",
	},
};

// Plot area: x in [-3.4, 3.4], y in [-2.6, 2.6]
const W = 680;
const H = 380;
const px = (x: number) => ((x + 3.4) / 6.8) * W;
const py = (y: number) => H - ((y + 2.6) / 5.2) * H;

const PPVQSimulation: React.FC = () => {
	const [params, setParams] = useState<Params>(PRESETS.ppvq.params);
	const [activePreset, setActivePreset] = useState<string>("ppvq");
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
			<SchematicCard
				title="PPVQ: pull-push toy"
				status="toy: exact Gaussian kernel weights, invented code qualities, paper numbers in the entry"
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
					<SchematicButton onClick={() => applyPreset("ppvq")} icon={RotateCcw}>
						Reset
					</SchematicButton>
				</div>
				<p className="text-[13px] text-ink2 leading-relaxed mb-4">
					{activePreset === "custom"
						? "Custom settings. Watch the hearing count: it is the number of codes the gradient actually reaches with a usable weight."
						: PRESETS[activePreset].note}
				</p>
				<div className="grid grid-cols-2 md:grid-cols-4 gap-4 mb-4">
					<DataReadout label="Codes hearing gradient" value={`${result.hearing} / ${CODES.length}`} />
					<DataReadout label="Pulled in" value={`${result.pulled}`} />
					<DataReadout label="Pushed away" value={`${result.pushed}`} />
					<DataReadout label="Paper (joint GEAR)" value="gFID -18 to -30%" />
				</div>
				<svg viewBox={`0 0 ${W} ${H}`} className="w-full rounded bg-black/40" role="img" aria-label="Codes around an encoder feature, pulled in green or pushed away in red">
					{result.codes.map((c, i) => (
						<g key={i}>
							<line
								x1={px(c.x)}
								y1={py(c.y)}
								x2={px(c.nextX)}
								y2={py(c.nextY)}
								stroke={c.pulled ? "#4cc764" : "#ff5c4d"}
								strokeWidth={1.5}
								opacity={0.8}
							/>
							<circle cx={px(c.nextX)} cy={py(c.nextY)} r={3 + c.weight * 60} fill={c.pulled ? "#4cc764" : "#ff5c4d"} opacity={0.9} />
							<circle cx={px(c.x)} cy={py(c.y)} r={2.5} fill="#e2e8f0" opacity={0.55} />
							{c.nearest && (
								<circle cx={px(c.x)} cy={py(c.y)} r={9} fill="none" stroke="#ffc400" strokeWidth={1.5} strokeDasharray="3 3" />
							)}
						</g>
					))}
					<circle cx={px(params.featureX)} cy={py(params.featureY)} r={7} fill="#f8fafc" stroke="#0f172a" strokeWidth={2} />
					<text x={px(params.featureX) + 12} y={py(params.featureY) + 4} fill="#e2e8f0" fontSize={12} fontFamily="monospace">
						encoder feature
					</text>
					<text x={12} y={H - 12} fill="#94a3b8" fontSize={11} fontFamily="monospace">
						white dots: codes now. coloured dots: after one update. dashed ring: nearest code.
					</text>
				</svg>
				<p className="text-[11px] font-mono text-mute mt-3">
					Anchored on the abstract: ImageNet 256x256, FVQ and IBQ quantizer swaps lower rFID at
					every codebook size tested, joint GEAR training lowers gFID by 18 to 30% relative to
					IBQ, every code kept in use. Code positions and qualities here are illustrative.
				</p>
			</SchematicCard>

			<SchematicCard title="Controls" status="drag a slider instead of trusting a figure">
				<div className="grid md:grid-cols-2 gap-x-6 gap-y-4">
					<label className="flex flex-col gap-1.5">
						<span className="text-[11px] font-mono text-mute flex items-center gap-1.5">
							<Magnet size={12} /> Kernel width sigma:{" "}
							<span className="text-ink1">{params.sigma.toFixed(2)}</span>
						</span>
						<input
							type="range" min={0.3} max={3.5} step={0.05} value={params.sigma}
							onChange={(e) => set("sigma", Number(e.target.value))}
							className="w-full accent-emerald-400"
						/>
					</label>
					<label className="flex flex-col gap-1.5">
						<span className="text-[11px] font-mono text-mute flex items-center gap-1.5">
							<Gauge size={12} /> Step size:{" "}
							<span className="text-ink1">{params.step.toFixed(2)}</span>
						</span>
						<input
							type="range" min={0.05} max={0.8} step={0.05} value={params.step}
							onChange={(e) => set("step", Number(e.target.value))}
							className="w-full accent-emerald-400"
						/>
					</label>
					<label className="flex flex-col gap-1.5">
						<span className="text-[11px] font-mono text-mute flex items-center gap-1.5">
							<Magnet size={12} /> Feature x:{" "}
							<span className="text-ink1">{params.featureX.toFixed(1)}</span>
						</span>
						<input
							type="range" min={-2.5} max={2.5} step={0.1} value={params.featureX}
							onChange={(e) => set("featureX", Number(e.target.value))}
							className="w-full accent-emerald-400"
						/>
					</label>
					<label className="flex flex-col gap-1.5">
						<span className="text-[11px] font-mono text-mute flex items-center gap-1.5">
							<Magnet size={12} /> Feature y:{" "}
							<span className="text-ink1">{params.featureY.toFixed(1)}</span>
						</span>
						<input
							type="range" min={-1.8} max={1.8} step={0.1} value={params.featureY}
							onChange={(e) => set("featureY", Number(e.target.value))}
							className="w-full accent-emerald-400"
						/>
					</label>
				</div>
				<div className="flex flex-wrap gap-2 mt-4">
					<SchematicButton
						onClick={() => set("mode", "ppvq")}
						className={params.mode === "ppvq" ? "border-mint-400 text-mint-400" : ""}
					>
						PPVQ routing
					</SchematicButton>
					<SchematicButton
						onClick={() => set("mode", "auxiliary")}
						className={params.mode === "auxiliary" ? "border-mint-400 text-mint-400" : ""}
					>
						Auxiliary losses
					</SchematicButton>
				</div>
				<p className="text-[11px] font-mono text-mute mt-4">
					What to try: switch to auxiliary losses and note that one code moves and the rest learn
					nothing. Then switch back and shrink sigma until the hearing count collapses. That is
					the old failure returning through a new knob.
				</p>
			</SchematicCard>
		</div>
	);
};

export default PPVQSimulation;
