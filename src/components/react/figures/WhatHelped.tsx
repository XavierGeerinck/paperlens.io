import React, { useState } from "react";
import { Figure, Tip, useWidth } from "./parts";
import { DOMAINS, MODELS, type PartKind, kindOf, signed } from "./rsibench";

const ROWS: { kind: PartKind; name: string; says: string }[] = [
	{ kind: "runs", name: "Changed how it works", says: "Loop, session or tools" },
	{ kind: "told", name: "Changed what it is told", says: "Instructions only" },
	{ kind: "other", name: "Changed something else", says: "Other parts, or a mix" },
];

const POINTS = MODELS.flatMap((m) =>
	m.runs.flatMap((run, i) => {
		const kind = kindOf(run);
		return kind ? [{ kind, change: run.lift, name: `${m.name}, ${DOMAINS[i].toLowerCase()}` }] : [];
	}),
);

/** the 21 runs that kept a change, split the way arXiv:2612.41450 splits them */
const WhatHelped: React.FC = () => {
	const [ref, width] = useWidth<HTMLDivElement>(700);
	const [over, setOver] = useState<{ x: number; y: number; text: string } | null>(null);
	const narrow = width < 560;
	const left = narrow ? 10 : 218;
	const right = width - 14;
	const sx = (v: number) => left + ((v + 10) / 24) * (right - left);
	const rowH = narrow ? 122 : 92;
	const r = narrow ? 6 : 7;
	const bottom = ROWS.length * rowH + 6;
	const height = bottom + 42;

	return (
		<Figure title="Changing how it works beat changing what it is told" note="Each dot is one AI in one kind of work: the 21 runs that kept a change. The upright bar is the average of the row. These groups were compared after the fact, so this is a pattern and not a proof.">
			<div ref={ref} className="relative" onPointerLeave={() => setOver(null)}>
				<svg
					width={width}
					height={height}
					className="block"
					role="img"
					aria-label={ROWS.map(({ kind, name }) => {
						const group = POINTS.filter((p) => p.kind === kind);
						return `${name}: ${group.filter((p) => p.change > 0).length} of ${group.length} runs improved, average ${signed(group.reduce((a, p) => a + p.change, 0) / group.length)} points`;
					}).join(". ")}
				>
					{[-10, -5, 0, 5, 10].map((t) => (
						<g key={t}>
							<line x1={sx(t)} x2={sx(t)} y1="4" y2={bottom} stroke={t === 0 ? "var(--fg4)" : "var(--bg2)"} strokeWidth={t === 0 ? 1.5 : 1} />
							<text x={sx(t)} y={bottom + 18} textAnchor={t === -10 && narrow ? "start" : "middle"} fontSize="14" fill="var(--fg2)">
								{t > 0 ? `+${t}` : t < 0 ? `−${-t}` : 0}
							</text>
						</g>
					))}
					<text x={(left + right) / 2} y={height - 2} textAnchor="middle" fontSize="14" fill="var(--fg2)">
						Change in exam score, in points
					</text>
					{ROWS.map(({ kind, name, says }, row) => {
						const group = POINTS.filter((p) => p.kind === kind).sort((a, b) => a.change - b.change);
						const average = group.reduce((a, p) => a + p.change, 0) / group.length;
						const improved = group.filter((p) => p.change > 0).length;
						const y0 = row * rowH + 6;
						const mid = y0 + (narrow ? 90 : 56);
						const placed: { x: number; lane: number }[] = [];
						return (
							<g key={kind}>
								<text x={narrow ? 0 : left - 18} y={narrow ? y0 + 18 : mid - 15} textAnchor={narrow ? "start" : "end"} fontSize="16" fontWeight="600" fill="var(--fg)" stroke="var(--bg0h)" strokeWidth="5" paintOrder="stroke">
									{name}
								</text>
								<text x={narrow ? 0 : left - 18} y={narrow ? y0 + 38 : mid + 5} textAnchor={narrow ? "start" : "end"} fontSize="14" fill="var(--fg2)" stroke="var(--bg0h)" strokeWidth="5" paintOrder="stroke">
									{says}
									{narrow ? `. ${improved} of ${group.length} improved` : ""}
								</text>
								{!narrow && (
									<text x={left - 18} y={mid + 25} textAnchor="end" fontSize="14" fill="var(--fg2)">
										{improved} of {group.length} improved
									</text>
								)}
								<line x1={sx(average)} x2={sx(average)} y1={mid - 24} y2={mid + 24} stroke="var(--fg)" strokeWidth="3" />
								{group.map((p) => {
									const x = sx(p.change);
									const lane = [0, -1, 1, -2, 2].find((l) => placed.every((q) => q.lane !== l || Math.abs(q.x - x) > r * 2 + 1)) ?? 0;
									placed.push({ x, lane });
									const y = mid + lane * (r * 2 + 1);
									return (
										<g key={p.name} onPointerEnter={() => setOver({ x, y, text: `${p.name}: ${signed(p.change)}` })}>
											<circle cx={x} cy={y} r={r + 5} fill="transparent" />
											<circle cx={x} cy={y} r={r} fill="var(--purple)" stroke="var(--bg0h)" strokeWidth="1.5" />
										</g>
									);
								})}
								<text x={sx(average)} y={mid - 31} textAnchor="middle" fontSize="15" fontWeight="600" fill="var(--fg)" stroke="var(--bg0h)" strokeWidth="5" paintOrder="stroke">
									{signed(average)}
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
		</Figure>
	);
};

export default WhatHelped;
