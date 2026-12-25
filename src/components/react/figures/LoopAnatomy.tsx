import React, { useState } from "react";
import { Figure, Pill, useWidth } from "./parts";

/** Table 2 of arXiv:2612.39353: which of the six positions each method fills, and with what. */
const POSITIONS = ["Observe", "Hand-over", "Change", "Hand-over", "Experiment", "Hand-over"];
interface Part {
	/** first and last position covered by this one operation */
	span: [number, number];
	does: string;
	nested?: boolean;
}
interface Method {
	name: string;
	says: string;
	parts: Part[];
}
const one = (i: number, does: string): Part => ({ span: [i, i], does });
const METHODS: Method[] = [
	{
		name: "A loop in a loop",
		says: "A whole child loop is plugged in where a single edit would go. The child has the same six positions, so it can hold a child of its own.",
		parts: [one(0, "Read the archive"), { span: [2, 4], does: "A complete child loop", nested: true }],
	},
	{
		name: "Free agent",
		says: "The agent decides everything itself, except its own score. That always comes from the gate.",
		parts: [one(0, "Agent"), one(1, "Agent"), one(2, "Agent"), one(3, "Agent"), one(4, "Score from the gate"), one(5, "Agent")],
	},
	{
		name: "GEPA",
		says: "A prompt optimiser, split into steps. Each step can be swapped or rewritten on its own.",
		parts: [one(0, "Select, roll out"), one(2, "Reflect, mutate"), one(3, "Filter the child"), one(4, "Score from the gate"), one(5, "Update the pool")],
	},
	{
		name: "RSIHub",
		says: "A library of search steps. It fills five of the six positions.",
		parts: [one(0, "Select, analyse, roll out"), one(2, "Mutate"), one(3, "Check it is new and valid"), one(4, "Score from the gate"), one(5, "Reflect, gate, record")],
	},
	{
		name: "FlashRSI",
		says: "One big operation covers the first half of the round. There are fewer places to step in and change it.",
		parts: [{ span: [0, 2], does: "Population search" }, one(4, "Score from the gate")],
	},
];

/** stages are long arcs, hand-overs short ones; clockwise from the top left */
const SWEEP = [84, 30, 84, 30, 84, 30];
const START = SWEEP.map((_, i) => -132 + SWEEP.slice(0, i).reduce((a, b) => a + b, 0));

const point = (deg: number, r: number) => [Math.cos((deg * Math.PI) / 180) * r, Math.sin((deg * Math.PI) / 180) * r];
const arc = (from: number, to: number, r: number) => {
	const [a, b] = point(from, r);
	const [c, d] = point(to, r);
	return `M${a.toFixed(2)},${b.toFixed(2)} A${r},${r} 0 ${to - from > 180 ? 1 : 0} 1 ${c.toFixed(2)},${d.toFixed(2)}`;
};
const GAP = 3.5;

/** one loop, and inside its wide span another, and so on: the same drawing at every depth */
const Ring: React.FC<{ method: Method; r: number; depth: number }> = ({ method, r, depth }) => (
	<g>
		{POSITIONS.map((_, i) => (
			<path key={i} d={arc(START[i] + GAP, START[i] + SWEEP[i] - GAP, r)} fill="none" stroke="var(--bg3)" strokeWidth={r * 0.045} strokeLinecap="round" />
		))}
		{method.parts.map((p) => {
			const [a, b] = p.span;
			const from = START[a] + GAP;
			const to = START[b] + SWEEP[b] - GAP;
			return <path key={a} d={arc(from, to, r)} fill="none" stroke={p.nested ? "var(--fg)" : "var(--c)"} strokeWidth={r * 0.11} strokeLinecap="round" />;
		})}
		{method.parts.some((p) => p.nested) && depth < 4 && (
			<g transform={`translate(${point(38, r * 0.36).map((v) => v.toFixed(2)).join(" ")})`}>
				<Ring method={method} r={r * 0.5} depth={depth + 1} />
			</g>
		)}
	</g>
);

const LoopAnatomy: React.FC = () => {
	const [pick, setPick] = useState(0);
	const [ref, width] = useWidth<HTMLDivElement>(700);
	const method = METHODS[pick];
	const size = Math.min(width, 330);
	return (
		<Figure title="Every improvement method, drawn as the same loop">
			<div className="flex flex-wrap gap-2 mb-4">
				{METHODS.map((m, i) => (
					<Pill key={m.name} on={i === pick} onClick={() => setPick(i)}>
						{m.name}
					</Pill>
				))}
			</div>
			<div ref={ref} className="flex flex-wrap items-center gap-x-10 gap-y-4">
				<svg width={size} height={size} viewBox="-122 -122 244 244" className="block shrink-0 mx-auto" role="img" aria-label={`${method.name}: ${method.parts.map((p) => p.does).join(", ")}.`}>
					<Ring method={method} r={106} depth={1} />
				</svg>
				<div className="flex-1 basis-[250px] min-w-0">
					<p className="text-[17px] leading-snug text-ink mb-3">{method.says}</p>
					<ol className="!list-none !p-0 text-[16px]">
						{POSITIONS.map((name, i) => {
							const part = method.parts.find((p) => i >= p.span[0] && i <= p.span[1]);
							const wide = part && part.span[0] !== part.span[1];
							const hand = i % 2 === 1;
							return (
								<li key={i} className="!mt-0 grid grid-cols-[14px_96px_minmax(0,1fr)] items-center gap-2 py-[5px]">
									<span className={`block self-stretch w-[5px] ${wide ? "" : "rounded-full"}`} style={{ background: part ? (part.nested ? "var(--fg)" : "var(--c)") : "var(--bg3)", marginBlock: wide && i < part.span[1] ? "0 -10px" : 0 }} />
									<span className={hand ? "text-ink4" : "text-ink font-semibold"}>{name}</span>
									<span className={part ? "text-ink1" : "text-ink4"}>{part ? (wide && i > part.span[0] ? "" : part.does) : "Empty"}</span>
								</li>
							);
						})}
					</ol>
				</div>
			</div>
		</Figure>
	);
};

export default LoopAnatomy;
