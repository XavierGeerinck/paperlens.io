import React, { useState } from "react";
import { Check, X } from "lucide-react";
import { Figure, Pill } from "./parts";

/**
 * The three kinds of training pair, with the examples of Figure 1 of
 * arXiv:2610.39302 and the retrieval scores of its Table 2 (one rotation fitted
 * on 1,000 pairs, frozen DINOv2 ViT-B/14, 1,000 Flickr test photos, 3 seeds).
 */
const RECIPES = [
	{
		name: "Two captions",
		term: "A good view",
		halves: ["A red sphere next to a blue cone.", "A blue cone behind a red ball."],
		who: ["One person", "Another person"],
		joined: "goes with",
		words: false,
		found: 246,
		says: "Two people chose their own words and their own order. The only thing left to learn from is the scene.",
	},
	{
		name: "Pieces of one caption",
		term: "A bad view",
		halves: ["a red ▢ next to", "▢ sphere next"],
		who: ["One person", "The same person"],
		joined: "goes with",
		words: true,
		found: 133,
		says: "Both pieces carry this writer’s choice of words. Learning to spot the writer is an easy way to match them.",
	},
	{
		name: "The next word",
		term: "Also a bad view",
		halves: ["a red sphere next", "to"],
		who: ["One person", "The same person"],
		joined: "is followed by",
		words: true,
		found: 118,
		says: "This is how language models learn. The start of a text and its next word come from one writer and one document.",
	},
];

const Scene: React.FC = () => (
	<svg viewBox="0 0 190 130" className="block w-full max-w-[210px] rounded-md bg-bg1" role="img" aria-label="A blue cone with a red ball next to it">
		<ellipse cx="78" cy="103" rx="34" ry="9" fill="var(--blue)" />
		<path d="M44,103 L78,20 L112,103 Z" fill="var(--blue)" />
		<path d="M78,20 L112,103 Q104,109 88,111 Z" fill="var(--bg0)" opacity="0.22" />
		<circle cx="124" cy="92" r="23" fill="var(--red)" stroke="var(--bg1)" strokeWidth="3" />
		<ellipse cx="117" cy="83" rx="7" ry="5" fill="var(--fg)" opacity="0.4" />
	</svg>
);

const Shares: React.FC<{ yes: boolean; children: React.ReactNode }> = ({ yes, children }) => {
	const Icon = yes ? Check : X;
	return (
		<span className="inline-flex items-center gap-2 text-[16px] text-ink1">
			<Icon size={18} strokeWidth={3} color={yes ? "var(--fg)" : "var(--fg4)"} aria-hidden="true" />
			<span className={yes ? "" : "text-ink4"}>
				{children}
				<span className="sr-only">{yes ? ": shared" : ": not shared"}</span>
			</span>
		</span>
	);
};

const ViewsFigure: React.FC = () => {
	const [at, setAt] = useState(0);
	const r = RECIPES[at];
	return (
		<Figure
			title="What a text AI can learn from depends on what it is told belongs together"
			note="The same small model and the same photo captions each time. Only the pairs differ. Averages of three runs, matched against photos by a separate image model, DINOv2. Blind guessing would find 1."
		>
			<div className="flex flex-wrap gap-2 mb-5">
				{RECIPES.map((x, i) => (
					<Pill key={x.name} on={i === at} onClick={() => setAt(i)}>
						{x.name}
					</Pill>
				))}
			</div>
			<div className="grid gap-x-7 gap-y-5 sm:grid-cols-[180px_minmax(0,1fr)] items-start">
				<div>
					<Scene />
					<p className="text-[14px] text-ink4 mt-1.5">The scene</p>
				</div>
				<div className="min-w-0">
					<div className="grid gap-2 md:grid-cols-[minmax(0,1fr)_auto_minmax(0,1fr)] md:items-center">
						{r.halves.map((h, i) => (
							<React.Fragment key={h}>
								{i === 1 && <span className="text-[14px] text-ink2 md:px-1">{r.joined}</span>}
								<div className="rounded-md bg-bg2 px-4 py-3">
									<p className="text-[14px] text-ink2">{r.who[i]}</p>
									<p className="text-[18px] leading-snug text-ink mt-0.5">{h}</p>
								</div>
							</React.Fragment>
						))}
					</div>
					<div className="flex flex-wrap items-center gap-x-5 gap-y-1.5 mt-4">
						<span className="text-[15px] text-ink2">Both halves share</span>
						<Shares yes>the scene</Shares>
						<Shares yes={r.words}>the writer’s words and style</Shares>
					</div>
					<p className="text-[16px] leading-snug text-ink1 mt-3 min-h-[66px] sm:min-h-[44px]" aria-live="polite">
						<b className="text-ink">{r.term}.</b> {r.says}
					</p>
				</div>
			</div>
			<p className="text-[15px] text-ink2 mt-5 mb-2">Photos, out of 1,000, whose own caption comes up first</p>
			<div className="grid gap-1.5">
				{RECIPES.map((x, i) => (
					<button key={x.name} type="button" onClick={() => setAt(i)} className="grid grid-cols-[112px_minmax(0,1fr)] sm:grid-cols-[180px_minmax(0,1fr)] gap-x-3 items-center text-left">
						<span className={`text-[15px] leading-tight ${i === at ? "text-ink font-semibold" : "text-ink2"}`}>{x.name}</span>
						<span className="flex items-center gap-2.5">
							<span className="block h-[22px] rounded-r-[4px]" style={{ width: `${(x.found / 246) * 82}%`, background: i === at ? "var(--c)" : "var(--bg3)" }} />
							<b className="text-[16px] text-ink font-semibold">{x.found}</b>
						</span>
					</button>
				))}
			</div>
		</Figure>
	);
};

export default ViewsFigure;
