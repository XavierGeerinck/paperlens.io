import React, { useMemo, useState } from "react";
import { Shuffle } from "lucide-react";
import { SchematicButton } from "../SketchElements";
import { idleRun } from "../simulations/PracticeGate";
import { Figure, Key, Pill, Tip, useWidth } from "./parts";
import { type RoundVerdict, THIRTY, THIRTY_START } from "./rsibench";

const WHY: Record<RoundVerdict, string> = {
	kept: "kept",
	screened: "dropped after one try per task",
	broke: "thrown out, broke a solved task",
	few: "thrown out, too few tasks improved",
	lower: "thrown out, score not higher",
};

interface Row {
	score: number;
	verdict: RoundVerdict;
	saved: number;
}

const REAL: Row[] = THIRTY.map(([score, verdict], i) => ({
	score,
	verdict,
	saved: THIRTY.slice(0, i + 1).reduce((saved, [s, v]) => (v === "kept" ? s : saved), THIRTY_START),
}));

/** Table 13 of arXiv:2612.41450, beside a toy run in which no change does anything */
const ThirtyRounds: React.FC = () => {
	const [idle, setIdle] = useState(false);
	const [seed, setSeed] = useState(1);
	const [over, setOver] = useState<number | null>(null);
	const [ref, width] = useWidth<HTMLDivElement>(700);

	const { start, rows } = useMemo(() => {
		if (!idle) return { start: THIRTY_START, rows: REAL };
		const run = idleRun(seed);
		return { start: run.start * 100, rows: run.candidates.map((c) => ({ score: c.score * 100, verdict: c.verdict, saved: c.saved * 100 })) };
	}, [idle, seed]);
	const kept = rows.filter((r) => r.verdict === "kept").length;
	const end = rows[rows.length - 1].saved;

	const narrow = width < 520;
	const h = narrow ? 270 : 310;
	const box = { l: 46, r: width - 10, t: 16, b: h - 42 };
	const sx = (round: number) => box.l + 8 + (round / 30) * (box.r - box.l - 16);
	const sy = (v: number) => box.b - ((Math.max(40, v) - 40) / 60) * (box.b - box.t);
	const n = (v: number) => v.toFixed(1);
	const stairs = `M${n(sx(0))},${n(sy(start))}${rows.map((r, i) => `H${n(sx(i + 1))}V${n(sy(r.saved))}`).join("")}`;

	return (
		<Figure
			title="One of these is a real AI rewriting itself 30 times. In the other, no change does anything."
			note="The real run is GPT-5.6-Sol on terminal tasks. The other is the toy from the top of the page, with the same rule and the same early check. Its scores start near 71% because its made-up tasks were set that way."
		>
			<div className="flex flex-wrap gap-2 mb-3">
				<Pill on={!idle} onClick={() => setIdle(false)}>
					The real run
				</Pill>
				<Pill on={idle} onClick={() => setIdle(true)}>
					30 changes that do nothing
				</Pill>
				{idle && (
					<SchematicButton onClick={() => setSeed((s) => s + 1)} icon={Shuffle}>
						Another one
					</SchematicButton>
				)}
			</div>
			<p className="text-[17px] leading-snug text-ink1 min-h-[48px]" aria-live="polite">
				Practice score <b className="text-ink">{Math.round(start)}%</b> to <b className="text-ink">{Math.round(end)}%</b>. Kept <b className="text-ink">{kept}</b> of 30 changes
				{idle ? ", though none of them does anything." : ", the last of them in round 4."}
			</p>
			<div ref={ref} className="relative">
				<svg
					width={width}
					height={h}
					className="block touch-pan-y"
					onPointerMove={(e) => {
						const x = e.clientX - e.currentTarget.getBoundingClientRect().left;
						const round = Math.round(((x - box.l - 8) / (box.r - box.l - 16)) * 30);
						setOver(round >= 1 && round <= 30 ? round : null);
					}}
					onPointerLeave={() => setOver(null)}
					role="img"
					aria-label={`${idle ? "Toy run" : "Real run"} of 30 rounds. The saved practice score goes from ${Math.round(start)} to ${Math.round(end)} percent and ${kept} changes are kept.`}
				>
					{[40, 60, 80, 100].map((v) => (
						<g key={v}>
							<line x1={box.l} x2={box.r} y1={sy(v)} y2={sy(v)} stroke="var(--bg2)" />
							<text x={box.l - 8} y={sy(v) + 5} textAnchor="end" fontSize="14" fill="var(--fg2)">
								{v}%
							</text>
						</g>
					))}
					{[1, 10, 20, 30].map((v) => (
						<text key={v} x={sx(v)} y={box.b + 19} textAnchor="middle" fontSize="14" fill="var(--fg2)">
							{v}
						</text>
					))}
					<text x={(box.l + box.r) / 2} y={h - 3} textAnchor="middle" fontSize="14" fill="var(--fg2)">
						Round
					</text>
					<path d={`${stairs}V${box.b}H${n(sx(0))}Z`} fill="var(--c)" fillOpacity="0.1" />
					<path d={stairs} fill="none" stroke="var(--c)" strokeWidth="2.5" strokeLinejoin="round" />
					<circle cx={sx(0)} cy={sy(start)} r={narrow ? 4 : 5} fill="var(--c)" stroke="var(--bg0h)" strokeWidth="1.5" />
					{rows.map((r, i) => {
						const x = sx(i + 1);
						const y = sy(r.score);
						const s = narrow ? 3 : 4;
						if (r.verdict === "kept") return <circle key={i} cx={x} cy={y} r={narrow ? 5 : 6.5} fill="var(--c)" stroke="var(--bg0h)" strokeWidth="2" />;
						if (r.verdict === "screened") return <path key={i} d={`M${n(x - s)},${n(y - s)}l${2 * s},${2 * s}M${n(x + s)},${n(y - s)}l${-2 * s},${2 * s}`} stroke="var(--fg4)" strokeWidth="2" strokeLinecap="round" />;
						return <circle key={i} cx={x} cy={y} r={narrow ? 3.2 : 4.5} fill="var(--bg0h)" stroke="var(--fg2)" strokeWidth="1.8" />;
					})}
					{over && <line x1={sx(over)} x2={sx(over)} y1={box.t} y2={box.b} stroke="var(--fg4)" />}
				</svg>
				{over && (
					<Tip x={sx(over)} y={box.t + 10} width={width}>
						Round {over}: {Math.round(rows[over - 1].score)}%, {WHY[rows[over - 1].verdict]}
					</Tip>
				)}
			</div>
			<div className="flex flex-wrap gap-x-5 gap-y-1 mt-2">
				<Key color="var(--c)">Practice score on file</Key>
				<Key color="var(--c)" dot>Kept</Key>
				<Key color="var(--fg2)" ring>Thrown out</Key>
				<span className="inline-flex items-center gap-2 text-[14px] text-ink2">
					<svg width="20" height="10" aria-hidden="true">
						<path d="M6.5,1.5l7,7M13.5,1.5l-7,7" stroke="var(--fg4)" strokeWidth="2" strokeLinecap="round" />
					</svg>
					Dropped after one try per task
				</span>
			</div>
		</Figure>
	);
};

export default ThirtyRounds;
