import React, { useState } from "react";
import { Figure, Key, Tip, useWidth } from "./parts";

/**
 * Figure 1 (right) of arXiv:2610.39302, redrawn. Positions were read off the
 * vector drawing in the paper's source; every value the text states matches.
 * `m` is millions of training samples, `at` the mutual 10-NN score with DINOv2
 * ViT-B on WIT-1024. The larger model has 109M parameters, the smaller 33M.
 */
type Point = { m: number; at: number; large?: boolean };
const SERIES: { name: string; color: string; points: Point[] }[] = [
	{
		name: "Good views",
		color: "var(--c)",
		points: [
			{ m: 20, at: 0.111 },
			{ m: 20, at: 0.104, large: true },
			{ m: 21.6, at: 0.108 },
			{ m: 21.6, at: 0.109, large: true },
			{ m: 40, at: 0.125 },
			{ m: 40, at: 0.116, large: true },
			{ m: 80, at: 0.125 },
			{ m: 900, at: 0.184, large: true },
		],
	},
	{
		name: "The next word",
		color: "var(--orange)",
		points: [
			{ m: 21.6, at: 0.071 },
			{ m: 40, at: 0.079 },
			{ m: 900, at: 0.111, large: true },
		],
	},
	{
		name: "Pieces of one text",
		color: "var(--fg2)",
		points: [
			{ m: 21.6, at: 0.053 },
			{ m: 40, at: 0.063 },
			{ m: 900, at: 0.088, large: true },
		],
	},
];
const GIANTS = 0.154;

/** a straight line through the points, against the logarithm of the samples */
function trend(points: Point[]) {
	const xs = points.map((p) => Math.log10(p.m));
	const mx = xs.reduce((a, b) => a + b, 0) / xs.length;
	const my = points.reduce((a, p) => a + p.at, 0) / xs.length;
	const slope = points.reduce((n, p, i) => n + (xs[i] - mx) * (p.at - my), 0) / xs.reduce((n, x) => n + (x - mx) ** 2, 0);
	return (m: number) => my + slope * (Math.log10(m) - mx);
}

const SamplesFigure: React.FC = () => {
	const [ref, width] = useWidth<HTMLDivElement>(760);
	const [over, setOver] = useState<{ s: number; p: number } | null>(null);
	const narrow = width < 520;
	const h = narrow ? 372 : 400;
	const box = { l: 44, r: width - (narrow ? 14 : 158), t: 14, b: h - 48 };
	// rounded, so that the server and the browser write the same numbers
	const sx = (m: number) => Math.round((box.l + ((Math.log10(m) - 1.2) / (3.02 - 1.2)) * (box.r - box.l)) * 10) / 10;
	const sy = (v: number) => Math.round((box.b - ((v - 0.04) / 0.155) * (box.b - box.t)) * 10) / 10;
	const all = SERIES.flatMap((s, si) => s.points.map((p, pi) => ({ si, pi, x: sx(p.m), y: sy(p.at) })));
	const hit = over && { series: SERIES[over.s], point: SERIES[over.s].points[over.p] };

	return (
		<Figure
			title="Good views reach with 21.6 million samples what next-word training reaches with 900 million"
			note="Higher means more agreement with DINOv2, a model that has only seen images. The score is the share of each item’s ten nearest neighbours that both maps have in common. Lines are trends drawn through the dots. Redrawn from Figure 1 of the paper."
		>
			<div className="flex flex-wrap gap-x-5 gap-y-1 mb-3">
				{SERIES.map((s) => (
					<Key key={s.name} color={s.color} dot>
						{s.name}
					</Key>
				))}
				<Key color="var(--fg)" dash>Qwen2.5, 72 billion parameters</Key>
			</div>
			<div ref={ref} className="relative">
				<svg
					width={width}
					height={h}
					className="block touch-pan-y"
					role="img"
					aria-label={SERIES.map((s) => `${s.name}: ${s.points.map((p) => `${p.at} at ${p.m} million samples`).join(", ")}`).join(". ")}
					onPointerMove={(e) => {
						const r = e.currentTarget.getBoundingClientRect();
						const [x, y] = [e.clientX - r.left, e.clientY - r.top];
						const best = all.reduce((a, b) => (Math.hypot(a.x - x, a.y - y) <= Math.hypot(b.x - x, b.y - y) ? a : b));
						setOver(Math.hypot(best.x - x, best.y - y) < 36 ? { s: best.si, p: best.pi } : null);
					}}
					onPointerLeave={() => setOver(null)}
				>
					{[0.05, 0.1, 0.15].map((v) => (
						<g key={v}>
							<line x1={box.l} x2={box.r} y1={sy(v)} y2={sy(v)} stroke="var(--bg2)" />
							<text x={box.l - 8} y={sy(v) + 5} textAnchor="end" fontSize="14" fill="var(--fg2)">
								{v.toFixed(2)}
							</text>
						</g>
					))}
					{[20, 50, 100, 300, 900].map((m) => (
						<text key={m} x={sx(m)} y={box.b + 20} textAnchor="middle" fontSize="14" fill="var(--fg2)">
							{m}M
						</text>
					))}
					<text x={(box.l + box.r) / 2} y={h - 5} textAnchor="middle" fontSize="14" fill="var(--fg2)">
						Training samples seen{narrow ? "" : " (each step to the right multiplies)"}
					</text>
					<line x1={box.l} x2={box.r} y1={sy(GIANTS)} y2={sy(GIANTS)} stroke="var(--fg)" strokeWidth="1.5" strokeDasharray="5 4" />
					<text x={box.l + 6} y={sy(GIANTS) - 8} fontSize="14" fill="var(--fg1)">
						Qwen2.5-72B, .154
					</text>
					{SERIES.map((s) => {
						const f = trend(s.points);
						return <line key={s.name} x1={sx(18)} x2={sx(950)} y1={sy(f(18))} y2={sy(f(950))} stroke={s.color} strokeWidth="2" opacity="0.5" />;
					})}
					<g stroke="var(--fg)" strokeWidth="2" fill="none">
						<path d={`M${sx(900) - 10},${sy(0.111)} L${sx(21.6) + 13},${sy(0.109)}`} />
						<path d={`M${sx(21.6) + 21},${sy(0.109) - 5} L${sx(21.6) + 13},${sy(0.109)} L${sx(21.6) + 21},${sy(0.109) + 5}`} />
					</g>
					<text x={sx(narrow ? 210 : 260)} y={sy(0.11) - 10} textAnchor="middle" fontSize="15" fontWeight="600" fill="var(--fg)" stroke="var(--bg0h)" strokeWidth="6" paintOrder="stroke">
						42 times fewer
					</text>
					{SERIES.map((s) =>
						s.points.map((p, i) =>
							p.large ? (
								<rect key={i} x={sx(p.m) - 5.5} y={sy(p.at) - 5.5} width="11" height="11" rx="1.5" fill={s.color} stroke="var(--bg0h)" strokeWidth="2" />
							) : (
								<circle key={i} cx={sx(p.m)} cy={sy(p.at)} r="6" fill={s.color} stroke="var(--bg0h)" strokeWidth="2" />
							),
						),
					)}
					{SERIES.map((s) => {
						const last = s.points[s.points.length - 1];
						return (
							<text key={s.name} x={narrow ? sx(last.m) + 4 : sx(last.m) + 14} y={sy(last.at) + (narrow ? -13 : 5)} textAnchor={narrow ? "end" : "start"} fontSize="15" fontWeight="600" fill="var(--fg)" stroke="var(--bg0h)" strokeWidth="5" paintOrder="stroke">
								{narrow ? last.at.toFixed(3).slice(1) : `${last.at.toFixed(3).slice(1)} ${s.name.toLowerCase()}`}
							</text>
						);
					})}
					{hit && <circle cx={sx(hit.point.m)} cy={sy(hit.point.at)} r="10" fill="none" stroke="var(--fg)" strokeWidth="2" />}
				</svg>
				{hit && (
					<Tip x={sx(hit.point.m)} y={sy(hit.point.at)} width={width}>
						{hit.series.name}: {hit.point.at.toFixed(3).slice(1)} after {hit.point.m}M
						<br />
						{hit.point.large ? "109M" : "33M"} parameters
					</Tip>
				)}
			</div>
			<p className="text-[14px] text-ink2 mt-1">Squares are the 109-million-parameter model, circles the 33-million one.</p>
		</Figure>
	);
};

export default SamplesFigure;
