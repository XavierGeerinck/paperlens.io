import React from "react";
import { Figure, useWidth } from "./parts";

/** Figure 3E and 3J of Vinyals et al. 2019. Zero is a bot that never acts. */
const ROWS = [
	{ name: "No human games at all", elo: 149 },
	{ name: "Only copies humans", elo: 936 },
	{ name: "Starts from human games", elo: 1020 },
	{ name: "And stays close to them", elo: 1400 },
	{ name: "And follows human strategies", elo: 1540 },
];
const BOTS = [
	{ name: "Easiest built-in bot", elo: 418 },
	{ name: "Elite built-in bot", elo: 603 },
];

const HumanGames: React.FC = () => {
	const [ref, width] = useWidth<HTMLDivElement>(700);
	const narrow = width < 560;
	const left = narrow ? 2 : 218;
	const right = width - 52;
	const rowH = narrow ? 54 : 38;
	const top = 52;
	const h = top + ROWS.length * rowH + 44;
	const sx = (v: number) => left + (v / 1600) * (right - left);
	// over the bars where there is room; behind them on a phone, where the names sit on the same lines
	const bots = BOTS.map((b, i) => (
			<g key={b.name}>
				<line x1={sx(b.elo)} x2={sx(b.elo)} y1={i ? 40 : 20} y2={h - 42} stroke="var(--fg)" strokeWidth="1.5" strokeDasharray="5 4" />
				<text x={sx(b.elo) + 7} y={i ? 47 : 25} fontSize="14" fill="var(--fg1)">
					{b.name}, {b.elo}
				</text>
			</g>
		));
	return (
		<Figure
			title="Without human games, AlphaStar rates below the easiest built-in bot"
			note="Each row adds something to the one above it, apart from “Only copies humans”, which never plays to win. Same small test setup as before: one map, one race, shorter training."
		>
			<div ref={ref}>
				<svg width={width} height={h} className="block" role="img" aria-label={[...ROWS, ...BOTS].map((r) => `${r.name}: ${r.elo}`).join(", ")}>
					{[0, 400, 800, 1200, 1600].map((v) => (
						<g key={v}>
							<line x1={sx(v)} x2={sx(v)} y1={top} y2={h - 42} stroke="var(--bg2)" />
							<text x={sx(v)} y={h - 25} textAnchor={v ? "middle" : narrow ? "start" : "middle"} fontSize="14" fill="var(--fg2)">
								{v.toLocaleString("en")}
							</text>
						</g>
					))}
					<text x={(left + right) / 2} y={h - 4} textAnchor="middle" fontSize="14" fill="var(--fg2)">
						Rating
					</text>
					{narrow && bots}
					{ROWS.map((r, i) => {
						const y = top + i * rowH + (narrow ? 22 : 7);
						const low = r.elo < 418;
						return (
							<g key={r.name}>
								<text x={narrow ? 2 : left - 14} y={narrow ? y - 7 : y + 17} textAnchor={narrow ? "start" : "end"} fontSize="15" fill="var(--fg)" stroke="var(--bg0h)" strokeWidth={narrow ? 5 : 0} paintOrder="stroke">
									{r.name}
								</text>
								<path d={`M${sx(0)},${y}H${sx(r.elo) - 4}a4,4 0 0 1 4,4v16a4,4 0 0 1 -4,4H${sx(0)}Z`} fill={low ? "var(--red)" : "var(--c)"} />
								<text x={sx(r.elo) + 9} y={y + 17} fontSize="15" fontWeight="600" fill="var(--fg)" stroke="var(--bg0h)" strokeWidth="5" paintOrder="stroke">
									{r.elo.toLocaleString("en")}
								</text>
							</g>
						);
					})}
					{!narrow && bots}
				</svg>
			</div>
		</Figure>
	);
};

export default HumanGames;
