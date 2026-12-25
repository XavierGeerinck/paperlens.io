import React, { useState } from "react";
import { Figure, Key, useWidth } from "./parts";

/** Section 4 and Figure 6b of Silver et al. 2017; hardware from the same section. 5 seconds per move. */
const ROWS = [
	{ name: "AlphaGo Fan", when: "October 2015", elo: 3144, runs: "176 GPUs", human: true, did: "Beat European champion Fan Hui 5 to 0" },
	{ name: "AlphaGo Lee", when: "March 2016", elo: 3739, runs: "48 TPUs", human: true, did: "Beat Lee Sedol, winner of 18 international titles" },
	{ name: "AlphaGo Master", when: "January 2017", elo: 4858, runs: "4 TPUs", human: true, did: "Beat top professionals 60 to 0 online" },
	{ name: "AlphaGo Zero", when: "October 2017", elo: 5185, bare: 3055, runs: "4 TPUs", human: false, did: "Beat Master 89 to 11, after a version trained for three days had beaten Lee 100 to 0" },
];
const chance = (gap: number) => {
	const p = 100 / (1 + 10 ** (-gap / 400));
	return p > 99.9 ? "over 99.9%" : p > 99 ? "over 99%" : p < 0.1 ? "under 0.1%" : p < 1 ? "under 1%" : `${p.toFixed(0)}%`;
};

const EloLadder: React.FC = () => {
	const [ref, width] = useWidth<HTMLDivElement>(720);
	const [over, setOver] = useState(3);
	const narrow = width < 560;
	const left = narrow ? 12 : 140;
	const right = width - (narrow ? 44 : 60);
	const rowH = narrow ? 62 : 48;
	const top = 8;
	const h = top + ROWS.length * rowH + 44;
	const sx = (v: number) => left + ((v - 2900) / 2400) * (right - left);
	const picked = ROWS[over];
	const odds = ROWS.filter((r) => r !== picked).map((r) => `${chance(picked.elo - r.elo)} of games against ${r.name.replace("AlphaGo ", "")}`);

	return (
		<Figure
			title="AlphaGo Zero with and without looking ahead"
			note="Ratings from the AlphaGo Zero paper, all at five seconds per move. A gap of 200 points means the stronger side wins about three games in four."
		>
			<div className="flex flex-wrap gap-x-5 gap-y-1 mb-2">
				<Key color="var(--fg)" dot>Learned from human games first</Key>
				<Key color="var(--c)" dot>Learned only from itself</Key>
				<Key color="var(--c)" ring>The same network, no looking ahead</Key>
			</div>
			<div ref={ref}>
				<svg width={width} height={h} className="block" role="img" aria-label={ROWS.map((r) => `${r.name}: ${r.elo}`).join(", ")}>
					{[3000, 3500, 4000, 4500, 5000].map((v) => (
						<g key={v}>
							<line x1={sx(v)} x2={sx(v)} y1={top} y2={h - 40} stroke="var(--bg2)" />
							<text x={sx(v)} y={h - 23} textAnchor="middle" fontSize="14" fill="var(--fg2)">
								{v.toLocaleString("en")}
							</text>
						</g>
					))}
					<text x={(left + right) / 2} y={h - 3} textAnchor="middle" fontSize="14" fill="var(--fg2)">
						Playing strength (Elo rating)
					</text>
					{ROWS.map((r, i) => {
						const y = top + i * rowH + (narrow ? 42 : rowH / 2);
						const color = r.human ? "var(--fg)" : "var(--c)";
						return (
							<g key={r.name} onPointerEnter={() => setOver(i)} onClick={() => setOver(i)}>
								<rect x="0" y={top + i * rowH} width={width} height={rowH} rx="6" fill={over === i ? "var(--bg1)" : "transparent"} />
								<text x={narrow ? 8 : left - 16} y={narrow ? y - 20 : y + 5} textAnchor={narrow ? "start" : "end"} fontSize="15" fontWeight="600" fill="var(--fg)">
									{r.name}
								</text>
								{r.bare && (
									<>
										<line x1={sx(r.bare)} x2={sx(r.elo)} y1={y} y2={y} stroke={color} strokeWidth="3" />
										<circle cx={sx(r.bare)} cy={y} r="6" fill="var(--bg0h)" stroke={color} strokeWidth="2.5" />
										<text x={narrow ? width - 8 : (sx(r.bare) + sx(r.elo)) / 2} y={narrow ? y - 20 : y - 9} textAnchor={narrow ? "end" : "middle"} fontSize="15" fill="var(--fg)">
											Looking ahead adds {(r.elo - r.bare).toLocaleString("en")}
										</text>
									</>
								)}
								<circle cx={sx(r.elo)} cy={y} r="7.5" fill={color} stroke="var(--bg0h)" strokeWidth="2" />
								<text x={sx(r.elo) + 14} y={y + 5} fontSize="15" fontWeight="600" fill="var(--fg)">
									{r.elo.toLocaleString("en")}
								</text>
							</g>
						);
					})}
				</svg>
			</div>
			<p className="text-[16px] leading-snug text-ink1 mt-3 min-h-[66px] sm:min-h-[44px]" aria-live="polite">
				<b className="text-ink">{picked.name}</b>, {picked.when}, ran on {picked.runs}. {picked.did}. On these ratings it would win {odds[0]}, {odds[1]} and {odds[2]}.
			</p>
		</Figure>
	);
};

export default EloLadder;
