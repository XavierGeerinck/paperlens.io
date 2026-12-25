import React, { useState } from "react";
import { Dumbbell, type DumbbellGroup } from "./Dumbbell";
import { Figure, Key, Pill } from "./parts";

/** Tables 8 and Figure 8 of arXiv:2612.40340. Means of three repeats on 35 held-out requests. */
type Cell = [from: number, to: number, low: number, high: number];
const DATA: { name: string; hard: Cell[]; standard: Cell[]; teacher?: { at: number; label: string } }[] = [
	{
		name: "Claude Haiku 5.5, taught by Sonnet 5.5",
		hard: [[58.1, 86.7, 82.9, 91.4], [58.1, 86.7, 82.9, 88.6], [58.1, 82.9, 80.0, 88.6]],
		standard: [[97.1, 97.1, 94.3, 100], [97.1, 99.0, 97.1, 100], [97.1, 100, 100, 100]],
		teacher: { at: 76.2, label: "Sonnet itself, no rules: 76%" },
	},
	{
		name: "GPT-6 Luna, taught by GPT-6.1 Sol",
		hard: [[38.1, 71.4, 68.6, 77.1], [38.1, 53.3, 45.7, 60.0], [38.1, 65.7, 62.9, 68.6]],
		standard: [[96.2, 91.4, 88.6, 94.3], [96.2, 89.5, 85.7, 91.4], [96.2, 94.3, 94.3, 94.3]],
		teacher: { at: 73.3, label: "Sol itself, no rules: 73%" },
	},
	{
		name: "Qwen3.8-27B, taught by Sonnet 5.5",
		hard: [[53.3, 67.6, 57.1, 77.1], [53.3, 71.4, 68.6, 74.3], [53.3, 59.0, 51.4, 65.7]],
		standard: [[86.7, 97.1, 97.1, 97.1], [86.7, 93.3, 91.4, 97.1], [86.7, 93.3, 91.4, 94.3]],
	},
];
const VARIANTS = ["Every edit kept", "Edits tested first", "Sees past edits"];

const RulebookResults: React.FC = () => {
	const [hard, setHard] = useState(true);
	const groups: DumbbellGroup[] = DATA.map((d) => ({
		name: d.name,
		mark: hard ? d.teacher : undefined,
		rows: (hard ? d.hard : d.standard).map(([from, to, low, high], i) => ({
			label: VARIANTS[i],
			from,
			to,
			spread: [low, high],
			color: to < from ? "var(--red)" : "var(--c)",
		})),
	}));
	if (hard)
		groups.push({
			name: "Qwen3.8-27B, teaching itself",
			rows: [{ label: VARIANTS[0], from: 53.3, to: 36.2, color: "var(--red)" }],
		});

	return (
		<Figure
			title="Requests solved, before and after the rules"
			note={
				hard
					? "35 unseen requests with more elaborate conditions, average of three repeats. Hover or tap a row for its starting value and spread. All nine taught versions improved. The one that taught itself got worse."
					: "35 unseen requests of the ordinary kind, average of three repeats. Haiku and Qwen held or improved. Luna lost two to seven points."
			}
		>
			<div className="flex flex-wrap items-center gap-2 mb-3">
				<Pill on={hard} onClick={() => setHard(true)}>
					Harder requests
				</Pill>
				<Pill on={!hard} onClick={() => setHard(false)}>
					Ordinary requests
				</Pill>
			</div>
			<div className="flex flex-wrap gap-x-5 gap-y-1 mb-2">
				<Key color="var(--fg2)" ring>Before</Key>
				<Key color="var(--c)" dot>After, better</Key>
				<Key color="var(--red)" dot>After, worse</Key>
			</div>
			<Dumbbell groups={groups} domain={[20, 100]} ticks={[20, 40, 60, 80, 100]} unit="%" axis="Requests solved" />
		</Figure>
	);
};

export default RulebookResults;
