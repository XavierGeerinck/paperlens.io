import React, { useMemo, useState } from "react";
import { RotateCcw, BookOpen, NotebookPen, Gauge } from "lucide-react";
import { SchematicCard, SchematicButton, DataReadout } from "../SketchElements";

// ---------------------------------------------------------------------------
// A toy of the closed-book cost arithmetic, not a model.
//
// The paper (arXiv:2612.28085) separates gathering evidence from reasoning
// over it: a tool call records relevant facts, then the engine hides the
// document and skips its KV blocks for all remaining steps. Across
// Qwen3.6-27B and Gemma-4-31B, with and without thinking, trained
// closed-book matches or exceeds vanilla accuracy while reducing modelled
// decode time; on Qwen3.6-27B in thinking mode it uses 0.17 times the
// decode time of vanilla thinking.
//
// This toy prices each decoding step by the KV it can see plus a fixed
// per-step cost (in equivalent tokens), and compares vanilla, a shorter
// reply with the document still visible, and closed-book. The arithmetic
// is exact given those assumptions. Accuracy is deliberately not modelled:
// the abstract reports it matched or exceeded vanilla, and an invented
// penalty curve would misrepresent that. Preset parameters are
// illustrative, not the paper's setup.
// ---------------------------------------------------------------------------

interface Params {
	docTokens: number; // document length in tokens (visible KV in vanilla)
	noteTokens: number; // notes recorded by the tool call
	replyTokens: number; // total generated tokens
	gatherShare: number; // share of generated tokens spent gathering evidence
	fixedCost: number; // fixed per-step cost, in equivalent visible tokens
}

interface Result {
	vanilla: number; // total cost, arbitrary units
	shortReply: number; // half the reply, document still visible
	closedBook: number; // gather with document, reason over notes
	closedRatio: number; // closed-book cost divided by vanilla cost
	shortRatio: number; // short-reply cost divided by vanilla cost
}

function simulate(p: Params): Result {
	const gatherSteps = p.replyTokens * p.gatherShare;
	const reasonSteps = p.replyTokens - gatherSteps;
	const vanilla = p.replyTokens * (p.fixedCost + p.docTokens);
	const shortReply = (p.replyTokens / 2) * (p.fixedCost + p.docTokens);
	const closedBook =
		gatherSteps * (p.fixedCost + p.docTokens) +
		reasonSteps * (p.fixedCost + p.noteTokens);
	return {
		vanilla,
		shortReply,
		closedBook,
		closedRatio: closedBook / vanilla,
		shortRatio: shortReply / vanilla,
	};
}

const PRESETS: Record<string, { label: string; params: Params; note: string }> = {
	longDoc: {
		label: "Long document, long thinking",
		params: { docTokens: 100000, noteTokens: 1000, replyTokens: 4000, gatherShare: 0.1, fixedCost: 5000 },
		note: "The regime the paper targets. Most generated tokens reason after the facts are found, and every one of them re-reads the document in vanilla decoding. The preset parameters are illustrative; the paper's measured claim is 0.17 times the modelled decode time on Qwen3.6-27B in thinking mode.",
	},
	shortReply: {
		label: "Just think shorter",
		params: { docTokens: 100000, noteTokens: 1000, replyTokens: 1000, gatherShare: 0.1, fixedCost: 5000 },
		note: "The reply-length lever. Halving the reply halves vanilla cost and does nothing to per-step cost, because the document is still visible. Under matched cost-aware training the authors find vanilla only shortens replies, while closed-book also lowers per-step cost.",
	},
	searchHeavy: {
		label: "Search-heavy workload",
		params: { docTokens: 100000, noteTokens: 1000, replyTokens: 4000, gatherShare: 0.7, fixedCost: 5000 },
		note: "The boundary. If most tokens are spent gathering and few reasoning, the document is visible for most of the run either way and the closed-book saving shrinks. Visibility only pays on the steps after the book closes.",
	},
	thickNotes: {
		label: "Notes copy the document",
		params: { docTokens: 100000, noteTokens: 60000, replyTokens: 4000, gatherShare: 0.1, fixedCost: 5000 },
		note: "The failure mode the KV-read penalty trains against. Notes that copy the source save nothing. Notes that are too thin fail the answer, which this toy does not model: the abstract reports accuracy matched or exceeded vanilla on Qwen3.6-27B and Gemma-4-31B.",
	},
};

const ClosedBookThinkingSimulation: React.FC = () => {
	const [params, setParams] = useState<Params>(PRESETS.longDoc.params);
	const [activePreset, setActivePreset] = useState<string>("longDoc");
	const result = useMemo(() => simulate(params), [params]);

	const set = <K extends keyof Params>(key: K, value: Params[K]) => {
		setParams((prev) => ({ ...prev, [key]: value }));
		setActivePreset("custom");
	};
	const applyPreset = (key: string) => {
		setParams(PRESETS[key].params);
		setActivePreset(key);
	};

	const bar = (label: string, ratio: number, colour: string) => (
		<div className="mb-4">
			<p className="text-[11px] font-mono text-mute mb-1">
				{label}{" "}
				<span className="text-ink1">{ratio.toFixed(2)}x vanilla</span>
			</p>
			<div className="flex h-6 rounded overflow-hidden bg-black/40">
				<div
					style={{ width: `${Math.min(100, ratio * 100)}%`, background: colour }}
					title={`${ratio.toFixed(2)}x vanilla`}
				/>
			</div>
		</div>
	);

	return (
		<div className="flex flex-col gap-4">
			<SchematicCard
				title="CLOSED-BOOK THINKING // VISIBILITY TOY"
				status="toy: exact cost arithmetic under stated assumptions, accuracy not modelled, paper numbers in the entry"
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
					<SchematicButton onClick={() => applyPreset("longDoc")} icon={RotateCcw}>
						Reset
					</SchematicButton>
				</div>
				<p className="text-[13px] text-ink2 leading-relaxed mb-4">
					{activePreset === "custom"
						? "Custom settings. Compare the short-reply bar with the closed-book bar: one cuts steps, the other cuts what every remaining step reads."
						: PRESETS[activePreset].note}
				</p>
				<div className="grid grid-cols-2 md:grid-cols-4 gap-4 mb-4">
					<DataReadout label="VANILLA COST" value="1.00x" />
					<DataReadout label="HALF REPLY COST" value={`${result.shortRatio.toFixed(2)}x`} />
					<DataReadout label="CLOSED-BOOK COST" value={`${result.closedRatio.toFixed(2)}x`} />
					<DataReadout label="PAPER (MODELLED)" value="0.17x" />
				</div>
				{bar("VANILLA, DOCUMENT VISIBLE EVERY STEP", 1, "#f87171")}
				{bar("HALF THE REPLY, DOCUMENT STILL VISIBLE", result.shortRatio, "#f59e0b")}
				{bar("CLOSED-BOOK, NOTES ONLY AFTER GATHERING", result.closedRatio, "#34d399")}
				<p className="text-[11px] font-mono text-mute">
					Anchored on the abstract: 0.17 times the modelled decode time of
					vanilla thinking on Qwen3.6-27B, accuracy matched or exceeded
					across Qwen3.6-27B and Gemma-4-31B with and without thinking.
					Preset parameters are illustrative, not the paper's setup.
				</p>
			</SchematicCard>

			<SchematicCard title="CONTROLS" status="drag a slider instead of trusting a figure">
				<div className="grid md:grid-cols-2 gap-x-6 gap-y-4">
					<label className="flex flex-col gap-1.5">
						<span className="text-[11px] font-mono text-mute flex items-center gap-1.5">
							<BookOpen size={12} /> Document tokens:{" "}
							<span className="text-ink1">{params.docTokens.toLocaleString()}</span>
						</span>
						<input
							type="range" min={10000} max={200000} step={5000} value={params.docTokens}
							onChange={(e) => set("docTokens", Number(e.target.value))}
							className="w-full accent-emerald-400"
						/>
					</label>
					<label className="flex flex-col gap-1.5">
						<span className="text-[11px] font-mono text-mute flex items-center gap-1.5">
							<NotebookPen size={12} /> Note tokens:{" "}
							<span className="text-ink1">{params.noteTokens.toLocaleString()}</span>
						</span>
						<input
							type="range" min={100} max={80000} step={100} value={params.noteTokens}
							onChange={(e) => set("noteTokens", Number(e.target.value))}
							className="w-full accent-emerald-400"
						/>
					</label>
					<label className="flex flex-col gap-1.5">
						<span className="text-[11px] font-mono text-mute flex items-center gap-1.5">
							<Gauge size={12} /> Generated tokens:{" "}
							<span className="text-ink1">{params.replyTokens.toLocaleString()}</span>
						</span>
						<input
							type="range" min={250} max={16000} step={250} value={params.replyTokens}
							onChange={(e) => set("replyTokens", Number(e.target.value))}
							className="w-full accent-emerald-400"
						/>
					</label>
					<label className="flex flex-col gap-1.5">
						<span className="text-[11px] font-mono text-mute flex items-center gap-1.5">
							<BookOpen size={12} /> Share of tokens gathering evidence:{" "}
							<span className="text-ink1">{(params.gatherShare * 100).toFixed(0)}%</span>
						</span>
						<input
							type="range" min={0.02} max={0.9} step={0.02} value={params.gatherShare}
							onChange={(e) => set("gatherShare", Number(e.target.value))}
							className="w-full accent-emerald-400"
						/>
					</label>
					<label className="flex flex-col gap-1.5">
						<span className="text-[11px] font-mono text-mute flex items-center gap-1.5">
							<Gauge size={12} /> Fixed per-step cost (equivalent tokens):{" "}
							<span className="text-ink1">{params.fixedCost.toLocaleString()}</span>
						</span>
						<input
							type="range" min={0} max={50000} step={1000} value={params.fixedCost}
							onChange={(e) => set("fixedCost", Number(e.target.value))}
							className="w-full accent-emerald-400"
						/>
					</label>
				</div>
				<p className="text-[11px] font-mono text-mute mt-4">
					What to try: raise the fixed per-step cost and watch the
					closed-book advantage shrink, because visibility only prices the
					KV-read part of a step. Then raise the gathering share. That is
					the boundary where hiding the document stops paying.
				</p>
			</SchematicCard>
		</div>
	);
};

export default ClosedBookThinkingSimulation;
