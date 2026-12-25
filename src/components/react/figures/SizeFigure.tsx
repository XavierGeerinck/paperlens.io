import React, { useState } from "react";
import { Figure, Key, Tip, useWidth } from "./parts";

/**
 * Tables 3, 15 and 16 of arXiv:2610.39302: mutual 10-NN with DINOv2 ViT-B on
 * WIT-1024, against millions of parameters. Language models are scored at their
 * best layer, as in Huh et al. 2024. `phone` is a shorter name, set above its
 * dot where the screen is narrow.
 */
type Model = { name: string; m: number; at: number; kind: "good" | "next" | "pieces"; tag?: "right" | "above" | "below"; phone?: string };
const MODELS: Model[] = [
	{ name: "Good views, 109M", m: 109, at: 0.184, kind: "good", tag: "right" },
	{ name: "Good views, 33M", m: 33, at: 0.125, kind: "good", tag: "right", phone: "Good views, 33M" },
	{ name: "Next word, same texts", m: 109, at: 0.111, kind: "next", tag: "right", phone: "Next word" },
	{ name: "Pieces, same texts", m: 109, at: 0.088, kind: "pieces", tag: "right" },
	{ name: "Qwen2.5-0.5B", m: 500, at: 0.102, kind: "next", tag: "below" },
	{ name: "Qwen2.5-1.5B", m: 1500, at: 0.108, kind: "next" },
	{ name: "Qwen2.5-3B", m: 3000, at: 0.125, kind: "next" },
	{ name: "Qwen2.5-7B", m: 7000, at: 0.118, kind: "next" },
	{ name: "Mistral-7B", m: 7000, at: 0.14, kind: "next" },
	{ name: "Llama-3-8B", m: 8000, at: 0.145, kind: "next" },
	{ name: "Qwen2.5-14B", m: 14000, at: 0.13, kind: "next" },
	{ name: "Qwen2.5-32B", m: 32000, at: 0.128, kind: "next" },
	{ name: "Llama-3-70B", m: 70000, at: 0.151, kind: "next" },
	{ name: "Qwen2.5-72B", m: 72000, at: 0.154, kind: "next", tag: "above" },
];
const COLOR = { good: "var(--c)", next: "var(--orange)", pieces: "var(--fg2)" };
const size = (m: number) => (m < 1000 ? `${m} million` : `${m / 1000} billion`);

const SizeFigure: React.FC = () => {
	const [ref, width] = useWidth<HTMLDivElement>(760);
	const [over, setOver] = useState<number | null>(null);
	const narrow = width < 520;
	const h = narrow ? 350 : 372;
	const box = { l: 44, r: width - 20, t: 18, b: h - 48 };
	// rounded, so that the server and the browser write the same numbers
	const sx = (m: number) => Math.round((box.l + ((Math.log10(m) - 1.35) / (5.08 - 1.35)) * (box.r - box.l)) * 10) / 10;
	const sy = (v: number) => Math.round((box.b - ((v - 0.075) / 0.12) * (box.b - box.t)) * 10) / 10;
	const picked = over === null ? null : MODELS[over];

	return (
		<Figure
			title="The best match with an image model comes from one of the smallest text models"
			note="Each dot is a text model, scored against DINOv2 on the benchmark of the 2024 paper that proposed the hypothesis. The 109M good-view score is the average of three runs. A fourth run, with a different setting, scored .121."
		>
			<div className="flex flex-wrap gap-x-5 gap-y-1 mb-3">
				<Key color={COLOR.good} dot>Learned from good views</Key>
				<Key color={COLOR.next} dot>Learned by guessing the next word</Key>
				<Key color={COLOR.pieces} dot>Learned from pieces</Key>
			</div>
			<div ref={ref} className="relative">
				<svg
					width={width}
					height={h}
					className="block touch-pan-y"
					role="img"
					aria-label={MODELS.map((m) => `${m.name}: ${m.at}`).join(", ")}
					onPointerMove={(e) => {
						const r = e.currentTarget.getBoundingClientRect();
						const far = (m: Model) => Math.hypot(sx(m.m) - (e.clientX - r.left), sy(m.at) - (e.clientY - r.top));
						const best = MODELS.reduce((a, m, i) => (far(m) < far(MODELS[a]) ? i : a), 0);
						setOver(far(MODELS[best]) < 34 ? best : null);
					}}
					onPointerLeave={() => setOver(null)}
				>
					{[0.1, 0.125, 0.15, 0.175].map((v) => (
						<g key={v}>
							<line x1={box.l} x2={box.r} y1={sy(v)} y2={sy(v)} stroke="var(--bg2)" />
							<text x={box.l - 8} y={sy(v) + 5} textAnchor="end" fontSize="14" fill="var(--fg2)">
								{v.toFixed(3).slice(1)}
							</text>
						</g>
					))}
					{(
						[
							[100, "100M"],
							[1000, "1B"],
							[10000, "10B"],
							[100000, "100B"],
						] as const
					).map(([m, name]) => (
						<text key={name} x={sx(m)} y={box.b + 20} textAnchor="middle" fontSize="14" fill="var(--fg2)">
							{name}
						</text>
					))}
					<text x={(box.l + box.r) / 2} y={h - 5} textAnchor="middle" fontSize="14" fill="var(--fg2)">
						Parameters in the text model{narrow ? "" : " (each label is ten times the last)"}
					</text>
					{MODELS.map((m, i) => (
						<g key={m.name}>
							<circle cx={sx(m.m)} cy={sy(m.at)} r={m.tag && m.m < 200 ? 8 : 6} fill={COLOR[m.kind]} stroke="var(--bg0h)" strokeWidth="2" />
							{over === i && <circle cx={sx(m.m)} cy={sy(m.at)} r="11" fill="none" stroke="var(--fg)" strokeWidth="2" />}
							{narrow && m.phone && (
								<text x={sx(m.m) - 8} y={sy(m.at) - 14} fontSize="15" fill="var(--fg)" stroke="var(--bg0h)" strokeWidth="5" paintOrder="stroke">
									{m.phone}, {m.at.toFixed(3).slice(1)}
								</text>
							)}
							{m.tag && !(narrow && (m.phone || m.tag === "below")) && (
								<text
									x={sx(m.m) + (m.tag === "right" ? 14 : m.m > 50000 ? 8 : 0)}
									y={sy(m.at) + (m.tag === "above" ? -14 : m.tag === "below" ? 21 : 5)}
									textAnchor={m.tag === "right" ? "start" : m.m > 50000 ? "end" : "middle"}
									fontSize="15"
									fontWeight={m.at === 0.184 ? 600 : 400}
									fill="var(--fg)"
									stroke="var(--bg0h)"
									strokeWidth="5"
									paintOrder="stroke"
								>
									{m.name}, {m.at.toFixed(3).slice(1)}
								</text>
							)}
						</g>
					))}
				</svg>
				{picked && (
					<Tip x={sx(picked.m)} y={sy(picked.at)} width={width}>
						{picked.name}: {picked.at.toFixed(3).slice(1)}
						<br />
						{size(picked.m)} parameters
					</Tip>
				)}
			</div>
		</Figure>
	);
};

export default SizeFigure;
