import React, { useState } from "react";
import { Figure, useWidth } from "./parts";

/** Figure 3C and 3D of Vinyals et al. 2019 */
const POINTS = [
	{ name: "Only itself", elo: 1519, worst: 46, color: "var(--orange)", says: "Nearly the top rating, but it loses more than half its games against its toughest past self." },
	{ name: "Itself and its past", elo: 1540, worst: 71, color: "var(--c)", says: "Half the games against itself, half against old versions, the hardest ones first. This is the mix AlphaStar builds on." },
	{ name: "Its past, hardest first", elo: 1273, worst: 70, color: "var(--fg)", says: "It remembers well, but without games against its equal it improves more slowly." },
	{ name: "Its past, all equally", elo: 1143, worst: 69, color: "var(--aqua)", says: "It remembers well, but most games are against players it already beats, so they teach it little." },
];

const MemoryFigure: React.FC = () => {
	const [ref, width] = useWidth<HTMLDivElement>(700);
	const [over, setOver] = useState(0);
	const narrow = width < 520;
	const h = narrow ? 330 : 350;
	const box = { l: 48, r: width - 16, t: 16, b: h - 48 };
	const sx = (v: number) => box.l + ((v - 1050) / 600) * (box.r - box.l);
	const sy = (v: number) => box.b - ((v - 40) / 40) * (box.b - box.t);
	const picked = POINTS[over];
	return (
		<Figure
			title="Almost the same rating, a very different memory"
			note="Four ways of choosing opponents, from Figure 3 of the AlphaStar paper. These are smaller test runs on one map with one race, not the final system."
		>
			<p className="text-[14px] text-ink2 mb-1">Win rate against its toughest past self</p>
			<div ref={ref}>
				<svg width={width} height={h} className="block" role="img" aria-label={POINTS.map((p) => `${p.name}: rating ${p.elo}, worst past match ${p.worst}%`).join(". ")}>
					{[40, 50, 60, 70, 80].map((v) => (
						<g key={v}>
							<line x1={box.l} x2={box.r} y1={sy(v)} y2={sy(v)} stroke={v === 50 ? "var(--fg4)" : "var(--bg2)"} strokeDasharray={v === 50 ? "5 5" : undefined} />
							<text x={box.l - 9} y={sy(v) + 5} textAnchor="end" fontSize="14" fill="var(--fg2)">
								{v}%
							</text>
						</g>
					))}
					<text x={box.l + 8} y={sy(50) - 8} fontSize="14" fill="var(--fg2)">
						Even match
					</text>
					{[1100, 1200, 1300, 1400, 1500, 1600].filter((_, i) => !narrow || i % 2 === 0).map((v) => (
						<text key={v} x={sx(v)} y={box.b + 20} textAnchor="middle" fontSize="14" fill="var(--fg2)">
							{v.toLocaleString("en")}
						</text>
					))}
					<text x={(box.l + box.r) / 2} y={h - 4} textAnchor="middle" fontSize="14" fill="var(--fg2)">
						Rating against outside opponents
					</text>
					<line x1={sx(1519)} y1={sy(46) - 12} x2={sx(1540)} y2={sy(71) + 13} stroke="var(--bg3)" strokeWidth="2" strokeDasharray="3 5" />
					{POINTS.map((p, i) => {
						const x = sx(p.elo);
						const y = sy(p.worst);
						const end = p.elo > 1400;
						const below = p.elo < 1200;
						// on a phone the names break over two lines, or the three at the top run into each other
						const cut = narrow && p.worst > 50 ? p.name.indexOf(" ", p.name.length / 2 - 2) : -1;
						const lines = cut > 0 ? [p.name.slice(0, cut), p.name.slice(cut + 1)] : [p.name];
						const beside = end && lines.length === 1;
						const first = beside ? y + 5 : below ? y + 29 : y - 18 - (lines.length - 1) * 17;
						return (
							<g key={p.name} onPointerEnter={() => setOver(i)} onClick={() => setOver(i)} className="cursor-pointer">
								<circle cx={x} cy={y} r="24" fill="transparent" />
								<circle cx={x} cy={y} r={over === i ? 11 : 8.5} fill={p.color} stroke="var(--bg0h)" strokeWidth="2" />
								<text textAnchor={beside ? "end" : "middle"} fontSize="15" fontWeight={over === i ? 650 : 500} fill="var(--fg)" stroke="var(--bg0h)" strokeWidth="5" paintOrder="stroke">
									{lines.map((l, k) => (
										<tspan key={l} x={beside ? x - 17 : x} y={first + k * 17}>
											{l}
										</tspan>
									))}
								</text>
							</g>
						);
					})}
				</svg>
			</div>
			<p className="text-[16px] leading-snug text-ink1 mt-3 min-h-[66px] sm:min-h-[44px]" aria-live="polite">
				<b className="text-ink">
					{picked.name}: rating {picked.elo.toLocaleString("en")}, {picked.worst}%.
				</b>{" "}
				{picked.says}
			</p>
		</Figure>
	);
};

export default MemoryFigure;
