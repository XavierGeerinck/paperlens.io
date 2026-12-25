import React, { useState } from "react";
import { Figure, Pill, useWidth } from "./parts";

/** "Populating the League" in the Methods of Vinyals et al. 2019 */
type Id = "main" | "hunter" | "critic";
const ROLES: { id: Id; name: string; job: string; count: string; reset: string; joins: string; mix: { to: "self" | "past" | "lost" | "main"; share?: number; text: string }[] }[] = [
	{
		id: "main",
		name: "Main agent",
		job: "Has to beat everyone. This is the player that goes out to meet humans.",
		count: "3, one per race",
		reset: "Never",
		joins: "A frozen copy at regular intervals",
		mix: [
			{ to: "self", share: 35, text: "against the main agents themselves" },
			{ to: "past", share: 50, text: "against all past players, hardest first" },
			{ to: "lost", share: 15, text: "against old versions it can no longer beat, and past main exploiters" },
		],
	},
	{
		id: "hunter",
		name: "Main exploiter",
		job: "Has one goal: find something the main agents cannot handle. It does not need to be good at anything else.",
		count: "3, one per race",
		reset: "Every time it joins",
		joins: "Once it beats all three main agents in over 70% of games, or time runs out",
		mix: [
			{ to: "main", text: "Against the main agents as they are now" },
			{ to: "past", text: "Against their older versions, half the time while it wins under 20%" },
		],
	},
	{
		id: "critic",
		name: "League exploiter",
		job: "Looks for a strategy that nobody in the whole league can answer.",
		count: "6, two per race",
		reset: "One time in four when it joins",
		joins: "Once it beats every player in the league in over 70% of games, or time runs out",
		mix: [{ to: "past", text: "Against all past players, hardest first" }],
	},
];

const LeagueMap: React.FC = () => {
	const [pick, setPick] = useState(0);
	const [ref, width] = useWidth<HTMLDivElement>(700);
	const role = ROLES[pick];
	const size = Math.min(width, 360);
	const W = 360;
	const H = 330;
	const pool = { x: 180, y: 172, r: 66 };
	const at: Record<Id, { x: number; y: number; w: number }> = { main: { x: 180, y: 34, w: 122 }, hunter: { x: 74, y: 296, w: 136 }, critic: { x: 284, y: 296, w: 142 } };
	const uses = (to: string) => role.mix.some((m) => m.to === to);
	const from = at[role.id];

	const arrows: string[] = [];
	if (role.id === "main") {
		arrows.push(`M${from.x + 52},${from.y - 17}c14,-26 52,-10 16,12`);
		arrows.push("M180,53V101");
	}
	if (role.id === "hunter") {
		arrows.push("M44,276C16,190 40,84 112,46");
		arrows.push("M92,276L132,228");
	}
	if (role.id === "critic") arrows.push("M268,276L228,228");

	return (
		<Figure title="Who trains against whom" note="Shares and rules from the paper's methods section. By the end of training the league held almost 900 different players.">
			<div className="flex flex-wrap gap-2 mb-4">
				{ROLES.map((r, i) => (
					<Pill key={r.id} on={i === pick} onClick={() => setPick(i)}>
						{r.name}
					</Pill>
				))}
			</div>
			<div ref={ref} className="flex flex-wrap items-center gap-x-10 gap-y-5">
				<svg width={size} height={(size * H) / W} viewBox={`0 0 ${W} ${H}`} className="block shrink-0 mx-auto" role="img" aria-label={`${role.name} trains: ${role.mix.map((m) => `${m.share ? `${m.share}% ` : ""}${m.text}`).join("; ")}.`}>
					<defs>
						<marker id="league-tip" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="5" markerHeight="5" orient="auto-start-reverse">
							<path d="M0,0L10,5L0,10Z" fill="var(--c)" />
						</marker>
					</defs>
					<circle cx={pool.x} cy={pool.y} r={pool.r} fill="var(--bg1)" stroke={uses("past") ? "var(--c)" : "var(--bg3)"} strokeWidth={uses("past") ? 2.5 : 1.5} />
					{Array.from({ length: 90 }, (_, i) => {
						const a = i * 2.39996;
						const r = Math.sqrt((i + 0.5) / 90) * (pool.r - 8);
						const lost = i % 7 === 3;
						return <circle key={i} cx={(pool.x + Math.cos(a) * r).toFixed(1)} cy={(pool.y + Math.sin(a) * r).toFixed(1)} r="2.4" fill={lost && uses("lost") ? "var(--c)" : "var(--fg4)"} opacity={lost && uses("lost") ? 1 : 0.5} />;
					})}
					<rect x={pool.x - 55} y={pool.y - 14} width="110" height="28" rx="6" fill="var(--bg1)" />
					<text x={pool.x} y={pool.y + 5} textAnchor="middle" fontSize="15" fontWeight="600" fill="var(--fg)">
						Past players
					</text>
					{arrows.map((d) => (
						<path key={d} d={d} fill="none" stroke="var(--c)" strokeWidth="3" markerEnd="url(#league-tip)" />
					))}
					{ROLES.map((r, i) => {
						const p = at[r.id];
						const on = r.id === role.id;
						const target = r.id === "main" && uses("main");
						return (
							<g key={r.id} onClick={() => setPick(i)} className="cursor-pointer">
								<rect x={p.x - p.w / 2} y={p.y - 18} width={p.w} height="36" rx="18" fill={on ? "var(--c)" : "var(--bg0h)"} stroke={on || target ? "var(--c)" : "var(--bg3)"} strokeWidth={target ? 2.5 : 1.5} />
								<text x={p.x} y={p.y + 5} textAnchor="middle" fontSize="15" fontWeight="600" fill={on ? "#0c0c0c" : "var(--fg)"}>
									{r.name}
								</text>
							</g>
						);
					})}
				</svg>
				<div className="flex-1 basis-[270px] min-w-0">
					<p className="text-[17px] leading-snug text-ink mb-4">{role.job}</p>
					<ul className="!list-none !p-0 !m-0">
						{role.mix.map((m) => (
							<li key={m.text} className="!mt-0 !mb-2.5 text-[16px] leading-snug text-ink1">
								{m.share && (
									<span className="block h-[8px] rounded-full bg-bg2 mb-1.5 overflow-hidden">
										<span className="block h-full rounded-full bg-[var(--c)]" style={{ width: `${m.share}%` }} />
									</span>
								)}
								{m.share && <b className="text-ink">{m.share}% </b>}
								{m.text}
							</li>
						))}
					</ul>
					<dl className="grid grid-cols-[auto_minmax(0,1fr)] gap-x-4 gap-y-1.5 mt-4 pt-4 border-t border-bg2 text-[15px] leading-snug">
						{(
							[
								["How many", role.count],
								["Joins the past players", role.joins],
								["Starts again", role.reset],
							] as const
						).map(([k, v]) => (
							<React.Fragment key={k}>
								<dt className="text-ink2">{k}</dt>
								<dd className="text-ink m-0">{v}</dd>
							</React.Fragment>
						))}
					</dl>
				</div>
			</div>
		</Figure>
	);
};

export default LeagueMap;
