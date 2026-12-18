import React, { useMemo, useState } from "react";
import { RotateCcw, Footprints, Route, Gauge } from "lucide-react";
import { SchematicCard, SchematicButton, DataReadout } from "../SketchElements";

// ---------------------------------------------------------------------------
// A toy of the DirectAct trade-off, not a robot.
//
// The paper (arXiv:2612.29037) zeroes the projected action content
// embeddings, supervises the full action chunk directly, and predicts in a
// single forward pass. Reported on Fast-WAM/RoboTwin: one-step flow
// matching and MeanFlow trail the ten-step baseline by over 12 points,
// DirectAct by less than 0.25 points. On LIBERO it trails the best method
// by 0.5 points. Expert speedup 7.74-9.47x, full policy 1.19-1.98x.
// Comparable or higher success in multi-route tests when each scene has
// one demonstrated route.
//
// This toy anchors on those points. The success-gap curve between one and
// ten denoising steps, and the penalty DirectAct pays as demonstrated
// routes multiply, are invented shapes, labelled as such. The latency
// arithmetic is exact: policy time is backbone time plus expert calls.
// ---------------------------------------------------------------------------

interface Params {
	steps: number; // denoising steps for the flow-matching expert, 1 to 10
	routes: number; // demonstrated routes per scene, 1 to 4 (toy penalty)
	expertShare: number; // share of ten-step policy latency spent in the expert
}

interface Result {
	flowGap: number; // points behind the ten-step baseline (toy curve, anchored)
	directGap: number; // points behind the ten-step baseline (toy penalty)
	flowLatency: number; // relative to ten-step policy = 1
	directLatency: number; // relative to ten-step policy = 1
	speedup: number; // ten-step policy time divided by DirectAct policy time
}

function simulate(p: Params): Result {
	// Anchored at the abstract: 1 step is over 12 points behind (use 12),
	// 10 steps is the baseline (0). The decay between is invented.
	const flowGap = p.steps >= 10 ? 0 : 12 * Math.pow((10 - p.steps) / 9, 1.6);
	// Anchored at one route: less than 0.25 points behind (use 0.25).
	// Extra routes are where a deterministic predictor should struggle;
	// the abstract does not measure that penalty, so this shape is invented.
	const directGap = 0.25 + 2.2 * (p.routes - 1) * (p.routes - 1);
	// Exact arithmetic: backbone share is fixed, expert share scales with
	// calls. Ten-step policy latency is normalised to 1.
	const backbone = 1 - p.expertShare;
	const flowLatency = backbone + (p.expertShare * p.steps) / 10;
	const directLatency = backbone + p.expertShare / 10;
	return {
		flowGap,
		directGap,
		flowLatency,
		directLatency,
		speedup: 1 / directLatency,
	};
}

const PRESETS: Record<string, { label: string; params: Params; note: string }> = {
	tenStep: {
		label: "Ten-step flow matching",
		params: { steps: 10, routes: 1, expertShare: 0.5 },
		note: "The baseline. Ten expert calls per chunk, and the success rate everything else is measured against. DirectAct gives up less than 0.25 points on RoboTwin to delete nine of those calls.",
	},
	oneStep: {
		label: "One-step flow matching",
		params: { steps: 1, routes: 1, expertShare: 0.5 },
		note: "The obvious shortcut, and it fails: over 12 points behind on RoboTwin, same as MeanFlow. Squeezing the generative process is not the same move as removing it.",
	},
	direct: {
		label: "DirectAct, one route",
		params: { steps: 10, routes: 1, expertShare: 0.5 },
		note: "One forward pass, zeroed action embeddings, direct supervision. Watch the latency readout: the expert speedup is large, the full-policy speedup is the honest, smaller number.",
	},
	multiRoute: {
		label: "DirectAct, many routes",
		params: { steps: 10, routes: 4, expertShare: 0.5 },
		note: "The qualifier. The abstract claims comparable or higher success when each scene has one demonstrated route. Genuinely branching demonstrations are where a deterministic predictor should pay, and this toy penalty is invented to show that shape.",
	},
};

const DirectActSimulation: React.FC = () => {
	const [params, setParams] = useState<Params>(PRESETS.direct.params);
	const [activePreset, setActivePreset] = useState<string>("direct");
	const result = useMemo(() => simulate(params), [params]);

	const set = <K extends keyof Params>(key: K, value: Params[K]) => {
		setParams((prev) => ({ ...prev, [key]: value }));
		setActivePreset("custom");
	};
	const applyPreset = (key: string) => {
		setParams(PRESETS[key].params);
		setActivePreset(key);
	};

	const bar = (label: string, value: number, max: number, colour: string, suffix: string) => (
		<div className="mb-4">
			<p className="text-[11px] font-mono text-mute mb-1">
				{label}{" "}
				<span className="text-ink1">
					{value.toFixed(2)}
					{suffix}
				</span>
			</p>
			<div className="flex h-6 rounded overflow-hidden bg-black/40">
				<div
					style={{
						width: `${Math.min(100, (value / max) * 100)}%`,
						background: colour,
					}}
					title={`${value.toFixed(2)}${suffix}`}
				/>
			</div>
		</div>
	);

	return (
		<div className="flex flex-col gap-4">
			<SchematicCard
				title="DIRECTACT // DENOISING STEPS TOY"
				status="toy: gap curve and route penalty invented, anchored points and paper numbers in the entry"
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
					<SchematicButton onClick={() => applyPreset("direct")} icon={RotateCcw}>
						Reset
					</SchematicButton>
				</div>
				<p className="text-[13px] text-ink2 leading-relaxed mb-4">
					{activePreset === "custom"
						? "Custom settings. Compare the two gaps: squeezing flow matching to fewer steps, versus deleting the denoising entirely."
						: PRESETS[activePreset].note}
				</p>
				<div className="grid grid-cols-2 md:grid-cols-4 gap-4 mb-4">
					<DataReadout label="FLOW GAP (POINTS)" value={result.flowGap.toFixed(2)} />
					<DataReadout label="DIRECTACT GAP (POINTS)" value={result.directGap.toFixed(2)} />
					<DataReadout label="EXPERT CALLS" value={`${params.steps} vs 1`} />
					<DataReadout label="POLICY SPEEDUP" value={`${result.speedup.toFixed(2)}x`} />
				</div>
				{bar("FLOW MATCHING SUCCESS GAP VS TEN-STEP BASELINE", result.flowGap, 14, "#f87171", " points")}
				{bar("DIRECTACT SUCCESS GAP VS TEN-STEP BASELINE", result.directGap, 14, "#34d399", " points")}
				{bar("FLOW MATCHING POLICY LATENCY (TEN-STEP = 1)", result.flowLatency, 1, "#f59e0b", "")}
				{bar("DIRECTACT POLICY LATENCY (TEN-STEP = 1)", result.directLatency, 1, "#2dd4bf", "")}
				<p className="text-[11px] font-mono text-mute">
					Anchored on the abstract: one-step flow matching over 12 points
					behind on Fast-WAM/RoboTwin, DirectAct under 0.25 points behind,
					0.5 points behind the best method on LIBERO, expert 7.74-9.47x
					faster, full policy 1.19-1.98x faster. The curve between anchors
					and the multi-route penalty are invented.
				</p>
			</SchematicCard>

			<SchematicCard title="CONTROLS" status="drag a slider instead of trusting a figure">
				<div className="grid md:grid-cols-2 gap-x-6 gap-y-4">
					<label className="flex flex-col gap-1.5">
						<span className="text-[11px] font-mono text-mute flex items-center gap-1.5">
							<Footprints size={12} /> Flow-matching denoising steps:{" "}
							<span className="text-ink1">{params.steps}</span>
						</span>
						<input
							type="range" min={1} max={10} step={1} value={params.steps}
							onChange={(e) => set("steps", Number(e.target.value))}
							className="w-full accent-emerald-400"
						/>
					</label>
					<label className="flex flex-col gap-1.5">
						<span className="text-[11px] font-mono text-mute flex items-center gap-1.5">
							<Route size={12} /> Demonstrated routes per scene (toy penalty):{" "}
							<span className="text-ink1">{params.routes}</span>
						</span>
						<input
							type="range" min={1} max={4} step={1} value={params.routes}
							onChange={(e) => set("routes", Number(e.target.value))}
							className="w-full accent-emerald-400"
						/>
					</label>
					<label className="flex flex-col gap-1.5">
						<span className="text-[11px] font-mono text-mute flex items-center gap-1.5">
							<Gauge size={12} /> Expert share of policy latency:{" "}
							<span className="text-ink1">
								{(params.expertShare * 100).toFixed(0)}%
							</span>
						</span>
						<input
							type="range" min={0.1} max={0.9} step={0.05} value={params.expertShare}
							onChange={(e) => set("expertShare", Number(e.target.value))}
							className="w-full accent-emerald-400"
						/>
					</label>
				</div>
				<p className="text-[11px] font-mono text-mute mt-4">
					What to try: drag denoising steps down to one and watch the flow
					gap, then compare it with the DirectAct gap at one route. Then push
					routes up and ask where your own demonstrations genuinely branch.
					That boundary is where denoising still has to earn its calls.
				</p>
			</SchematicCard>
		</div>
	);
};

export default DirectActSimulation;
