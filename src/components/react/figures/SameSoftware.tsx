import React, { useState } from "react";
import { Figure, Key, Tip, useWidth } from "./parts";
import { MODELS, RETESTS, signed } from "./rsibench";

const percent = (v: number) => `${Math.round(v)}%`;
/** the average change over the seven models */
const AVERAGE = 3.75;

/**
 * How far an exam score moves when nothing is changed, next to how far it moved
 * in the main run. The re-tests are the starting scores of the paper's other
 * Terminal experiments, which began from the same untouched software.
 */
const SameSoftware: React.FC = () => {
	const [ref, width] = useWidth<HTMLDivElement>(700);
	const [over, setOver] = useState<{ x: number; y: number; text: string } | null>(null);
	const narrow = width < 520;
	const left = narrow ? 8 : 150;
	const right = width - (narrow ? 10 : 18);
	const sx = (v: number) => left + ((v - 28) / 42) * (right - left);
	const r = narrow ? 5.5 : 6.5;
	const step = r * 2 + 3;
	const rowH = narrow ? 124 : 104;
	const top = 48;
	const height = top + RETESTS.length * rowH + 40;

	return (
		<Figure
			title="How far does a score move when nothing has changed?"
			note="Terminal tasks only, 15 tasks with three tries each. The re-tests are the starting scores of the authors’ other experiments, which all began from the same untouched software."
		>
			<div ref={ref} className="relative" onPointerLeave={() => setOver(null)}>
				<svg
					width={width}
					height={height}
					className="block"
					role="img"
					aria-label={RETESTS.map(({ name, scores }) => {
						const main = MODELS.find((m) => m.name === name)!.runs[0];
						return `${name}: untouched software scored ${percent(Math.min(...scores))} to ${percent(Math.max(...scores))} in ${scores.length} other tests. Main run ${percent(main.before)} to ${percent(main.after)}`;
					}).join(". ")}
				>
					{[30, 40, 50, 60, 70].map((t) => (
						<g key={t}>
							<line x1={sx(t)} x2={sx(t)} y1={top - 6} y2={height - 36} stroke="var(--bg2)" />
							<text x={sx(t)} y={height - 18} textAnchor={t === 70 ? "end" : "middle"} fontSize="14" fill="var(--fg2)">
								{t}%
							</text>
						</g>
					))}
					<text x={(left + right) / 2} y={height - 1} textAnchor="middle" fontSize="14" fill="var(--fg2)">
						Exam score
					</text>

					{/* the headline, as a length */}
					<g stroke="var(--fg1)" strokeWidth="2">
						<line x1={sx(30)} x2={sx(30 + AVERAGE)} y1="20" y2="20" />
						<line x1={sx(30)} x2={sx(30)} y1="14" y2="26" />
						<line x1={sx(30 + AVERAGE)} x2={sx(30 + AVERAGE)} y1="14" y2="26" />
					</g>
					<text x={sx(30 + AVERAGE) + 10} y="25" fontSize="15" fill="var(--fg1)">
						{narrow ? "average gain in the paper, 3.75" : "the average gain in the paper: 3.75 points"}
					</text>

					{RETESTS.map(({ name, scores }, row) => {
						const main = MODELS.find((m) => m.name === name)!.runs[0];
						const y0 = top + row * rowH;
						const base = y0 + (narrow ? 72 : 50);
						const lane = base + (narrow ? 30 : 32);
						const seen: Record<string, number> = {};
						const moved = main.kept.length > 0;
						return (
							<g key={name}>
								<text x={narrow ? 0 : left - 16} y={narrow ? y0 + 18 : base + 2} textAnchor={narrow ? "start" : "end"} fontSize="16" fontWeight="600" fill="var(--fg)" stroke="var(--bg0h)" strokeWidth="5" paintOrder="stroke">
									{name}
								</text>
								{!narrow && (
									<text x={left - 16} y={lane + 5} textAnchor="end" fontSize="14" fill="var(--fg2)">
										main run
									</text>
								)}
								<line x1={sx(Math.min(...scores))} x2={sx(Math.max(...scores))} y1={base + r + 3} y2={base + r + 3} stroke="var(--fg4)" strokeWidth="1.5" />
								{scores.map((s, i) => {
									const at = (seen[s] = (seen[s] ?? -1) + 1);
									const x = sx(s);
									const y = base - r - at * step + r;
									return (
										<g key={i} onPointerEnter={() => setOver({ x, y, text: `Untouched software: ${percent(s)}` })}>
											<circle cx={x} cy={y} r={r + 5} fill="transparent" />
											<circle cx={x} cy={y} r={r} fill="var(--bg0h)" stroke="var(--fg2)" strokeWidth="2" />
										</g>
									);
								})}
								<g onPointerEnter={() => setOver({ x: sx(main.after), y: lane, text: `Main run: ${percent(main.before)} to ${percent(main.after)}` })}>
									<rect x={sx(Math.min(main.before, main.after)) - 12} y={lane - 12} width={sx(main.after) - sx(main.before) + 24} height="24" fill="transparent" />
									<line x1={sx(main.before)} x2={sx(main.after)} y1={lane} y2={lane} stroke="var(--purple)" strokeWidth="3" />
									<circle cx={sx(main.before)} cy={lane} r={r - 0.5} fill="var(--bg0h)" stroke="var(--purple)" strokeWidth="2.5" />
									{moved && <circle cx={sx(main.after)} cy={lane} r={r + 0.5} fill="var(--purple)" stroke="var(--bg0h)" strokeWidth="1.5" />}
								</g>
								<text x={sx(main.after) + 14} y={lane + 5} fontSize="15" fontWeight="600" fill="var(--fg)">
									{moved ? signed(main.lift) : "kept no change"}
								</text>
							</g>
						);
					})}
				</svg>
				{over && (
					<Tip x={over.x} y={over.y} width={width}>
						{over.text}
					</Tip>
				)}
			</div>
			<div className="flex flex-wrap gap-x-5 gap-y-1 mt-2">
				<Key color="var(--fg2)" ring>Untouched software, other tests</Key>
				<Key color="var(--purple)" dot>Main run, before and after rewriting</Key>
			</div>
		</Figure>
	);
};

export default SameSoftware;
