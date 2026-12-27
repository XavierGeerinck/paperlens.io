import React, { useState } from "react";
import { Dumbbell } from "./Dumbbell";
import { Figure, Key, Pill } from "./parts";
import { DOMAINS, MODELS, signed } from "./rsibench";

const SCOPES = [
	{ name: "All 50 tasks", tasks: "" },
	{ name: "Terminal", tasks: "15 jobs on a command line, such as recovering a damaged database." },
	{ name: "Environment", tasks: "15 open-ended jobs with feedback along the way, such as writing a program that plays NetHack." },
	{ name: "Software", tasks: "8 changes to existing software projects, checked with tests." },
	{ name: "Science", tasks: "12 scientific questions, answered by writing code that works through the data supplied." },
];

/** Table 2 of arXiv:2612.41450 */
const RsiResults: React.FC = () => {
	const [scope, setScope] = useState(0);
	const rows = MODELS.map((m) => {
		const run = scope ? m.runs[scope - 1] : null;
		const { before, after, lift } = run ?? m;
		return { label: m.name, from: before, to: after, lift, color: "var(--purple)", verdict: run && !run.kept.length ? "none kept" : signed(lift) };
	}).sort((a, b) => b.to - a.to);
	const mean = rows.reduce((sum, r) => sum + r.lift, 0) / rows.length;
	const up = rows.filter((r) => r.lift > 0).length;
	return (
		<Figure
			title="The exam, before and after five rounds of rewriting"
			note="Share of unseen tasks passed. The environment tasks give partial marks, so there it is an average mark. Every task was tried three times. Each line is one search, run once."
		>
			<div className="flex flex-wrap gap-2 mb-3">
				{SCOPES.map((s, i) => (
					<Pill key={s.name} on={scope === i} onClick={() => setScope(i)}>
						{s.name}
					</Pill>
				))}
			</div>
			<p className="text-[16px] leading-snug text-ink1 mb-2 min-h-[44px]">
				{scope === 0 ? `Every AI ended higher than it began, by ${mean.toFixed(2)} points on average.` : `${SCOPES[scope].tasks} ${up} of 7 improved, ${mean.toFixed(1)} points on average.`}
			</p>
			<Dumbbell groups={[{ rows }]} domain={[0, 100]} ticks={[0, 20, 40, 60, 80, 100]} pad={26} unit="%" axis={scope ? `Exam score, ${DOMAINS[scope - 1].toLowerCase()} tasks` : "Exam score, all tasks"} digits={0} labelWidth={150} />
			<div className="flex flex-wrap gap-x-5 gap-y-1 mt-2">
				<Key color="var(--fg2)" ring>Untouched software</Key>
				<Key color="var(--purple)" dot>After five rounds</Key>
			</div>
		</Figure>
	);
};

export default RsiResults;
