import React, { useState } from "react";
import { Figure, Key, useWidth } from "./parts";
import { HARNESS, type Part } from "./rsibench";

const BLOCK = 7;
const PARTS = HARNESS.flatMap((g) => g.parts.map((p) => ({ ...p, group: g.name })));
const STEP = (360 - BLOCK * HARNESS.length) / PARTS.length;
const MOST = Math.max(...PARTS.map((p) => p.tried));

/** middle of each part's slice in degrees, clockwise from the top; the first two groups fill the right half */
const ANGLE = (() => {
	let at = -90 + BLOCK / 2;
	return HARNESS.flatMap((g) => {
		const middles = g.parts.map((_, i) => at + (i + 0.5) * STEP);
		at += g.parts.length * STEP + BLOCK;
		return middles;
	});
})();

const n = (v: number) => v.toFixed(2);
const point = (deg: number, r: number): [number, number] => [Math.cos((deg * Math.PI) / 180) * r, Math.sin((deg * Math.PI) / 180) * r];
/** a slice of a ring */
const slice = (mid: number, half: number, r0: number, r1: number) => {
	const [a, b, c, d] = [point(mid - half, r0), point(mid - half, r1), point(mid + half, r1), point(mid + half, r0)];
	return `M${n(a[0])},${n(a[1])}L${n(b[0])},${n(b[1])}A${n(r1)},${n(r1)} 0 0 1 ${n(c[0])},${n(c[1])}L${n(d[0])},${n(d[1])}A${n(r0)},${n(r0)} 0 0 0 ${n(a[0])},${n(a[1])}Z`;
};

/** the heights closest to `want` that leave each line at least `room` below the one before it */
function spread(want: number[], room: number[]): number[] {
	let sum = 0;
	const floor = room.map((r) => (sum += r));
	const blocks: { total: number; count: number }[] = [];
	want.forEach((w, i) => {
		blocks.push({ total: w - floor[i], count: 1 });
		while (blocks.length > 1) {
			const [a, b] = blocks.slice(-2);
			if (a.total / a.count <= b.total / b.count) break;
			blocks.splice(-2, 2, { total: a.total + b.total, count: a.count + b.count });
		}
	});
	return blocks.flatMap((b) => Array<number>(b.count).fill(b.total / b.count)).map((shift, i) => shift + floor[i]);
}

const counted = (p: Part) => (p.tried ? `Rewritten in ${p.tried} of the 140 rounds, kept ${p.kept === 1 ? "once" : `${p.kept} times`}.`.replace("kept 0 times", "never kept") : "No AI ever touched it.");

/** The model in the middle, locked, and the 18 parts of software around it that an AI could rewrite. */
const HarnessAnatomy: React.FC = () => {
	const [pick, setPick] = useState(PARTS.findIndex((p) => p.name === "Coding Session"));
	const [ref, width] = useWidth<HTMLDivElement>(700);
	const wide = width >= 720;
	const h = wide ? 412 : Math.min(width, 330);
	const R = wide ? 168 : h / 2 - 4;
	const core = R * 0.34;
	const ring = { a: R * 0.4, b: R * 0.54 };
	const bar = (rounds: number) => ring.b + 4 + (rounds / MOST) * (R - ring.b - 4);
	const cx = width / 2;
	const cy = h / 2 + (wide ? 8 : 0);
	const chosen = PARTS[pick];

	// the names stand in two columns, each as level with its slice as the others allow
	const side = (right: boolean) => {
		const groups = right ? HARNESS.slice(0, 2) : HARNESS.slice(2).reverse();
		const lines = groups.flatMap((g, gi) => {
			const names = (right ? g.parts : [...g.parts].reverse()).map((p) => {
				const index = PARTS.findIndex((q) => q.name === p.name);
				return { title: p.name, index, want: cy + point(ANGLE[index], R + 8)[1] + 5, room: 23 };
			});
			return [{ title: g.name, index: -1, want: names[0].want - 23, room: gi ? 35 : 0 }, ...names];
		});
		const at = spread(lines.map((l) => l.want), lines.map((l) => l.room));
		return lines.map((l, i) => ({ ...l, y: at[i] }));
	};

	return (
		<Figure
			title="A model, and the 18 parts of software around it"
			note="Longer bars were rewritten in more rounds. Green is the share that was kept. The model in the middle stayed locked throughout. The part names are those of Pi, the open-source harness the study used; the five groups are this page’s."
		>
			<div ref={ref}>
				<svg width={width} height={h} className="block select-none" role="img" aria-label={PARTS.map((p) => `${p.name}: rewritten in ${p.tried} rounds, kept in ${p.kept}`).join(". ")}>
					{wide &&
						[true, false].flatMap((right) =>
							side(right).map((l) => {
								const x = cx + (right ? 1 : -1) * 200;
								const on = l.index === pick;
								if (l.index < 0)
									return (
										<text key={l.title} x={x} y={l.y} textAnchor={right ? "start" : "end"} fontSize="14" fill="var(--fg4)">
											{l.title}
										</text>
									);
								const [px, py] = point(ANGLE[l.index], bar(PARTS[l.index].tried) + 4);
								const [kx, ky] = point(ANGLE[l.index], R + 8);
								return (
									<g key={l.title} className="cursor-pointer" onClick={() => setPick(l.index)} onPointerEnter={() => setPick(l.index)}>
										<path d={`M${n(cx + px)},${n(cy + py)}L${n(cx + kx)},${n(cy + ky)}L${n(x + (right ? -8 : 8))},${n(l.y - 5)}`} fill="none" stroke={on ? "var(--fg)" : "var(--bg3)"} strokeWidth={on ? 1.5 : 1} />
										<rect x={right ? x - 6 : x - 150} y={l.y - 17} width="156" height="23" fill="transparent" />
										<text x={x} y={l.y} textAnchor={right ? "start" : "end"} fontSize="16" fontWeight={on ? 600 : 400} fill={on ? "var(--fg)" : PARTS[l.index].tried ? "var(--fg1)" : "var(--fg4)"}>
											{l.title}
										</text>
									</g>
								);
							}),
						)}
					<g transform={`translate(${n(cx)} ${n(cy)})`}>
						{PARTS.map((p, i) => {
							const on = i === pick;
							return (
								<g key={p.name} className="cursor-pointer" onClick={() => setPick(i)} onPointerEnter={() => wide && setPick(i)}>
									<path d={slice(ANGLE[i], STEP / 2, core, R)} fill="transparent" />
									<path d={slice(ANGLE[i], STEP / 2 - 0.9, ring.a, ring.b)} fill={on ? "var(--fg)" : p.tried ? "var(--fg4)" : "var(--bg3)"} />
									{p.tried > 0 && <path d={slice(ANGLE[i], STEP / 2 - 2.4, ring.b + 4, bar(p.tried))} fill="var(--bg3)" />}
									{p.kept > 0 && <path d={slice(ANGLE[i], STEP / 2 - 2.4, ring.b + 4, bar(p.kept))} fill="var(--c)" />}
								</g>
							);
						})}
						<circle r={n(core)} fill="var(--bg1)" stroke="var(--fg2)" strokeWidth="2" />
						{/* a padlock */}
						<g transform={`translate(0 ${wide ? -13 : -12})`} stroke="var(--fg)" strokeWidth="2.4" fill="none">
							<path d="M-6,-2v-6a6,6 0 0 1 12,0v6" />
							<rect x="-10" y="-2" width="20" height="15" rx="2.5" fill="var(--fg)" />
						</g>
						<text y={wide ? 21 : 20} textAnchor="middle" fontSize="15" fontWeight="600" fill="var(--fg)">
							The model
						</text>
						{wide && (
							<text y="38" textAnchor="middle" fontSize="14" fill="var(--fg2)">
								locked
							</text>
						)}
					</g>
				</svg>
			</div>
			<div className="border-t border-bg2 mt-4 pt-3 min-h-[112px] sm:min-h-[86px]" aria-live="polite">
				<p className="text-[18px] leading-snug text-ink">
					<b>{chosen.name}</b> <span className="text-[15px] text-ink4">{chosen.group.toLowerCase()}</span>
				</p>
				<p className="text-[16px] leading-snug text-ink1 mt-1">
					{chosen.does} {counted(chosen)}
				</p>
			</div>
			{!wide && (
				<div className="mt-3">
					{HARNESS.map((g) => (
						<p key={g.name} className="!mt-2 text-[15px] leading-relaxed text-ink4">
							{g.name}:{" "}
							{g.parts.map((p, i) => {
								const at = PARTS.findIndex((q) => q.name === p.name);
								return (
									<React.Fragment key={p.name}>
										<button type="button" onClick={() => setPick(at)} aria-pressed={at === pick} className={`inline py-0.5 underline underline-offset-4 decoration-1 ${at === pick ? "text-ink font-semibold decoration-[color:var(--c)] decoration-2" : "text-ink1 decoration-bg3"}`}>
											{p.name}
										</button>
										{i < g.parts.length - 1 ? ", " : ""}
									</React.Fragment>
								);
							})}
						</p>
					))}
				</div>
			)}
			<div className="flex flex-wrap gap-x-5 gap-y-1 mt-3">
				<Key color="var(--c)" dot>Kept</Key>
				<Key color="var(--bg3)" dot>Rewritten, then thrown out</Key>
				<span className="text-[14px] text-ink2">{wide ? "Point at a part to see what it does." : "Tap a part to see what it does."}</span>
			</div>
		</Figure>
	);
};

export default HarnessAnatomy;
