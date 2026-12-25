import React from "react";
import { Dumbbell } from "./Dumbbell";
import { Figure, Key } from "./parts";

/** Table 5 of arXiv:2612.39353: colour error, 30 rounds per run, one run each. Lower is better. */
const ROWS = [
	{ label: "GEPA", dev: [14.59, 11.39], test: [19.16, 26.05] },
	{ label: "Hill Climbing", dev: [12.44, 10.84], test: [15.76, 15.76] },
	{ label: "OPRO", dev: [9.81, 13.08], test: [39.83, 30.24] },
] as const;

const row = (label: string, [from, to]: readonly [number, number]) => ({
	label,
	from,
	to,
	color: to < from ? "var(--green)" : to > from ? "var(--red)" : "var(--fg2)",
	verdict: to < from ? "better" : to > from ? "worse" : "same",
});

const PracticeVsTest: React.FC = () => (
	<Figure
		title="Adding a second loop: what it did in practice, and in the exam"
		note="Colour error on the AISLE Color Safety task, so further left is better. One run per setting. No method improved on both."
	>
		<div className="flex flex-wrap gap-x-5 gap-y-1 mb-2">
			<Key color="var(--fg2)" ring>One loop</Key>
			<Key color="var(--green)" dot>Two loops, better</Key>
			<Key color="var(--red)" dot>Two loops, worse</Key>
		</div>
		<Dumbbell
			groups={[
				{ name: "Practice cases, which the search can see", rows: ROWS.map((r) => row(r.label, r.dev)) },
				{ name: "Test cases, which it never sees", rows: ROWS.map((r) => row(r.label, r.test)) },
			]}
			domain={[0, 44]}
			ticks={[0, 10, 20, 30, 40]}
			axis="Colour error, lower is better"
			digits={1}
			labelWidth={118}
		/>
	</Figure>
);

export default PracticeVsTest;
