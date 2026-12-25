import React, { useState } from "react";
import { Figure, Key, Tip, useWidth } from "./parts";

/**
 * Figure 5 of arXiv:2612.39353, redrawn. The 72 scores were read off the vector
 * drawing in the PDF; the four the text states (1558, 2168, 2239, 2283) match.
 */
const SCORES = [
	1558, 1571, 1575, 1734, 1827, 1840, 1876, 1932, 1969, 1837, 1934, 1887, 2005, 1962, 2029, 1977, 2036, 1982, 2001, 1981, 1983, 1994, 2081, 2040,
	2044, 2168, 2034, 2047, 2104, 2010, 1944, 2087, 1959, 1992, 2018, 2088, 2126, 2009, 2012, 1972, 1960, 2151, 2076, 2112, 2027, 2038, 1977, 2094,
	2112, 2048, 2119, 2239, 2140, 2143, 2235, 2135, 2177, 2134, 2093, 2159, 2166, 2066, 2125, 2167, 2190, 2053, 2114, 2197, 2185, 2178, 2196, 2283,
];

const STALLS = [
	{ from: 18, to: 25, hit: 26, fix: "Jump away, undo if it fails", long: "The new idea: disturb the solution on purpose, and roll back exactly if it does not help." },
	{ from: 27, to: 51, hit: 52, fix: "Make time slots agree", long: "The new idea: find routes that agree across all time slots, instead of solving each slot alone." },
	{ from: 56, to: 71, hit: 72, fix: "Save verified progress", long: "The new idea: keep a checked solution saved at all times, so running out of time costs nothing." },
];

const StallFigure: React.FC = () => {
	const [ref, width] = useWidth<HTMLDivElement>(780);
	const [over, setOver] = useState<number | null>(null);
	const [picked, setPicked] = useState(0);
	const narrow = width < 520;
	const h = narrow ? 290 : 340;
	const box = { l: 46, r: width - 14, t: 34, b: h - 44 };
	const sx = (n: number) => box.l + ((n - 0.2) / 72.6) * (box.r - box.l);
	const sy = (v: number) => box.b - ((v - 1500) / 850) * (box.b - box.t);
	const stall = STALLS[picked];

	let best = 0;
	const record = SCORES.map((s) => (best = Math.max(best, s)));
	const steps = record.map((v, i) => `${i ? `H${sx(i + 1).toFixed(1)}` : `M${sx(1).toFixed(1)}`}${i ? "V" : ","}${sy(v).toFixed(1)}`).join("");

	return (
		<Figure
			title="Stuck for 8, 25 and 16 attempts. Each time, one change of method set a new record."
			note="Every dot is one complete solver for a network-routing contest, scored on 12 practice cases. Dashed lines mark the moment the top loop rewrote the middle loop. One run, redrawn from Figure 5 of the paper, which decides who leads as each attempt enters. So attempt 23 plots above the old record without ending the first stall."
		>
			<div className="flex flex-wrap gap-2 mb-2">
				{STALLS.map((s, i) => (
					<button
						key={s.hit}
						type="button"
						aria-pressed={picked === i}
						onClick={() => setPicked(i)}
						className={`px-4 py-2 rounded-full border text-[15px] leading-tight font-semibold ${picked === i ? "bg-[var(--c)] border-[color:var(--c)] text-onhue" : "border-bg3 text-ink1 hover:border-[color:var(--c)]"}`}
					>
						{i + 1}. {s.fix}
					</button>
				))}
			</div>
			<p className="text-[16px] leading-snug text-ink1 min-h-[44px]">
				{stall.long} Attempt {stall.hit} scored <b className="text-ink">{SCORES[stall.hit - 1].toLocaleString("en")}</b> and took the lead.
			</p>
			<div ref={ref} className="relative">
				<svg
					width={width}
					height={h}
					className="block touch-pan-y"
					onPointerMove={(e) => {
						const x = e.clientX - e.currentTarget.getBoundingClientRect().left;
						const n = Math.round(((x - box.l) / (box.r - box.l)) * 72.6 + 0.2);
						setOver(n >= 1 && n <= 72 ? n : null);
					}}
					onPointerLeave={() => setOver(null)}
					role="img"
					aria-label="Scores of 72 attempts. The record moves at attempts 26, 52 and 72, right after each change of method."
				>
					{STALLS.map((s, i) => (
						<g key={s.hit} onClick={() => setPicked(i)} className="cursor-pointer">
							<rect x={sx(s.from - 0.5)} y={box.t} width={sx(s.to + 0.5) - sx(s.from - 0.5)} height={box.b - box.t} fill="var(--c)" fillOpacity={picked === i ? 0.2 : 0.08} />
							<text x={(sx(s.from) + sx(s.to)) / 2} y={box.b - 10} textAnchor="middle" fontSize="14" fill="var(--fg1)">
								{narrow ? s.to - s.from + 1 : `${s.to - s.from + 1} stuck`}
							</text>
						</g>
					))}
					{[1600, 1800, 2000, 2200].map((v) => (
						<g key={v}>
							<line x1={box.l} x2={box.r} y1={sy(v)} y2={sy(v)} stroke="var(--bg2)" />
							<text x={box.l - 8} y={sy(v) + 5} textAnchor="end" fontSize="14" fill="var(--fg2)">
								{v.toLocaleString("en")}
							</text>
						</g>
					))}
					{[1, 20, 40, 60, 72].map((v) => (
						<text key={v} x={sx(v)} y={box.b + 19} textAnchor="middle" fontSize="14" fill="var(--fg2)">
							{v}
						</text>
					))}
					<text x={(box.l + box.r) / 2} y={h - 4} textAnchor="middle" fontSize="14" fill="var(--fg2)">
						Attempt
					</text>
					{STALLS.map((s) => (
						<line key={s.hit} x1={sx(s.hit - 0.5)} x2={sx(s.hit - 0.5)} y1={box.t - 6} y2={box.b} stroke="var(--fg)" strokeWidth="1.5" strokeDasharray="6 4" />
					))}
					<path d={steps} fill="none" stroke="var(--c)" strokeWidth="2.5" />
					{SCORES.map((s, i) => {
						const at = STALLS.findIndex((x) => x.hit === i + 1);
						return at >= 0 ? null : <circle key={i} cx={sx(i + 1)} cy={sy(s)} r={narrow ? 2.4 : 3.6} fill="var(--fg2)" stroke="var(--bg0h)" strokeWidth="1" />;
					})}
					{STALLS.map((s, i) => (
						<g key={s.hit}>
							<circle cx={sx(s.hit)} cy={sy(SCORES[s.hit - 1])} r="8" fill="var(--c)" stroke="var(--bg0h)" strokeWidth="2.5" />
							<text x={sx(s.hit) + (i === 2 ? 8 : 0)} y={sy(SCORES[s.hit - 1]) - 14} textAnchor={i === 2 ? "end" : "start"} fontSize="15" fontWeight="600" fill="var(--fg)" stroke="var(--bg0h)" strokeWidth="6" paintOrder="stroke">
								{SCORES[s.hit - 1].toLocaleString("en")}
							</text>
						</g>
					))}
					{over && <circle cx={sx(over)} cy={sy(SCORES[over - 1])} r="7" fill="none" stroke="var(--fg)" strokeWidth="2" />}
				</svg>
				{over && (
					<Tip x={sx(over)} y={sy(SCORES[over - 1])} width={width}>
						Attempt {over} scored {SCORES[over - 1].toLocaleString("en")}
					</Tip>
				)}
			</div>
			<div className="flex flex-wrap gap-x-5 gap-y-1 mt-2">
				<Key color="var(--fg2)" dot>One attempt</Key>
				<Key color="var(--c)">Highest plotted so far</Key>
				<Key color="var(--c)" dot>First attempt after a rewrite</Key>
				<Key color="var(--fg)" dash>The rewrite</Key>
			</div>
		</Figure>
	);
};

export default StallFigure;
