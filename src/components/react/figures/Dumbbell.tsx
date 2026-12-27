import React, { useState } from "react";
import { useWidth } from "./parts";

export interface DumbbellRow {
	label: string;
	from: number;
	to: number;
	/** lowest and highest of the repeats behind `to` */
	spread?: [number, number];
	color: string;
	/** said after the end value, so direction never rests on colour alone */
	verdict?: string;
}

export interface DumbbellGroup {
	name?: string;
	rows: DumbbellRow[];
	/** one reference value for the whole group */
	mark?: { at: number; label: string };
}

/** before and after, one row each, on one shared scale */
export const Dumbbell: React.FC<{
	groups: DumbbellGroup[];
	domain: [number, number];
	ticks: number[];
	unit?: string;
	axis: string;
	digits?: number;
	labelWidth?: number;
	/** room between the names and the scale, for the label of a score that falls to near its start */
	pad?: number;
}> = ({ groups, domain, ticks, unit = "", axis, digits = 0, labelWidth = 150, pad = 0 }) => {
	const [ref, width] = useWidth<HTMLDivElement>(620);
	const [over, setOver] = useState<string | null>(null);
	const narrow = width < 480;
	const left = (narrow ? 18 : labelWidth) + pad;
	const right = width - (narrow ? 22 : 70);
	const rowH = narrow ? 50 : 34;
	const sx = (v: number) => left + ((v - domain[0]) / (domain[1] - domain[0])) * (right - left);

	let y = 6;
	const laid = groups.map((g) => {
		const top = y;
		if (g.name) y += 30;
		if (g.mark) y += 20;
		const start = y;
		const rows = g.rows.map((r) => {
			const at = y + (narrow ? 34 : rowH / 2);
			y += rowH;
			return { ...r, y: at };
		});
		const end = y;
		y += 14;
		return { ...g, top, start, end, rows };
	});
	const height = y + 34;

	return (
		<div ref={ref}>
			<svg width={width} height={height} className="block" role="img" aria-label={groups.flatMap((g) => g.rows.map((r) => `${g.name ? `${g.name}, ` : ""}${r.label}: ${r.from} to ${r.to}${unit}`)).join(". ")}>
				{ticks.map((t) => (
					<g key={t}>
						<line x1={sx(t)} x2={sx(t)} y1={4} y2={y} stroke="var(--bg2)" />
						<text x={sx(t)} y={y + 14} textAnchor="middle" fontSize="14" fill="var(--fg2)">
							{t}
							{unit}
						</text>
					</g>
				))}
				<text x={(left + right) / 2} y={height - 2} textAnchor="middle" fontSize="14" fill="var(--fg2)">
					{axis}
				</text>
				{laid.map((g, gi) => (
					<g key={g.name ?? gi}>
						{g.name && (
							<text x={0} y={g.top + 19} fontSize="17" fontWeight="600" fill="var(--fg)">
								{g.name}
							</text>
						)}
						{g.mark && (
							<>
								<line x1={sx(g.mark.at)} x2={sx(g.mark.at)} y1={g.start - 3} y2={g.end} stroke="var(--fg2)" strokeWidth="1.5" strokeDasharray="6 4" />
								<text x={sx(g.mark.at)} y={g.start - 9} textAnchor={sx(g.mark.at) > width * 0.6 ? "end" : "middle"} fontSize="14" fill="var(--fg1)">
									{g.mark.label}
								</text>
							</>
						)}
						{g.rows.map((r) => {
							const id = `${gi}-${r.label}`;
							const on = over === id;
							const same = Math.abs(r.to - r.from) < 0.005;
							const ahead = r.to >= r.from;
							const end = `${r.to.toFixed(digits)}${unit}`;
							return (
								<g key={r.label} onPointerEnter={() => setOver(id)} onPointerLeave={() => setOver(null)}>
									<rect x="0" y={r.y - (narrow ? 32 : rowH / 2)} width={width} height={rowH} fill={on ? "var(--bg1)" : "transparent"} />
									<text x={narrow ? 0 : left - pad - 14} y={narrow ? r.y - 15 : r.y + 5} textAnchor={narrow ? "start" : "end"} fontSize="15" fill="var(--fg1)">
										{r.label}
										{narrow && r.verdict ? `, ${r.verdict}` : ""}
									</text>
									{r.spread && (on || narrow) && <line x1={sx(r.spread[0])} x2={sx(r.spread[1])} y1={r.y + 9} y2={r.y + 9} stroke="var(--fg4)" strokeWidth="1.5" />}
									<line x1={sx(r.from)} x2={sx(r.to)} y1={r.y} y2={r.y} stroke={r.color} strokeWidth="3" />
									<circle cx={sx(r.from)} cy={r.y} r="5" fill="var(--bg0h)" stroke="var(--fg2)" strokeWidth="2" />
									{!same && <circle cx={sx(r.to)} cy={r.y} r="6.5" fill={r.color} stroke="var(--bg0h)" strokeWidth="2" />}
									<text x={sx(r.to) + (ahead ? 13 : -13)} y={r.y + 5} textAnchor={ahead ? "start" : "end"} fontSize="15" fontWeight="600" fill="var(--fg)" stroke="var(--bg0h)" strokeWidth="6" paintOrder="stroke">
										{end}
									</text>
									{on && !same && (
										<text x={sx(r.from) + (ahead ? -11 : 11)} y={r.y + 5} textAnchor={ahead ? "end" : "start"} fontSize="14" fill="var(--fg2)">
											{r.from.toFixed(digits)}
											{unit}
										</text>
									)}
									{!narrow && r.verdict && (
										<text x={width} y={r.y + 5} textAnchor="end" fontSize="14" fill="var(--fg2)">
											{r.verdict}
										</text>
									)}
								</g>
							);
						})}
					</g>
				))}
			</svg>
		</div>
	);
};
