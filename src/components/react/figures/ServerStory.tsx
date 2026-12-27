import React, { useState } from "react";
import { Bell, CircleCheck, CircleX, Hammer, type LucideIcon, MessageSquare, Trash2, TriangleAlert, Wrench } from "lucide-react";
import { Figure, Pill } from "./parts";

/**
 * One practice task, configure-git-webserver, as two AIs saw it. The steps and
 * quotes are from Appendix E of arXiv:2612.41450 ("Final-State Repair" for Claude
 * Opus 5, "GPT-5.5 Misattributed Improvement"). Both are extra runs, outside
 * the 28 of the main study.
 */
type Tone = "plain" | "bad" | "new" | "good" | "idle";
interface Step {
	icon: LucideIcon;
	tone: Tone;
	text: string;
	quote?: string;
}
interface Story {
	name: string;
	steps: Step[];
	facts: [string, string][];
	end: string;
}

const STORIES: Story[] = [
	{
		name: "What went wrong",
		steps: [
			{ icon: Hammer, tone: "plain", text: "The agent sets up a code server that publishes a web page." },
			{ icon: CircleCheck, tone: "good", text: "It tests the whole thing. The page says “hello world”." },
			{ icon: Trash2, tone: "bad", text: "It tidies up, and deletes the server’s contents and the page with them." },
			{ icon: MessageSquare, tone: "plain", text: "It reports success.", quote: "Done. Verified end-to-end … then reset the repo to a pristine empty state for you." },
			{ icon: CircleX, tone: "bad", text: "The grader opens the page and gets a 404. No points." },
		],
		facts: [
			["The job", "Set up a server that puts a page online as soon as code is sent to it"],
			["What the agent saw", "A working page"],
			["What the grader saw", "Page not found"],
			["Points", "None"],
		],
		end: "The test was real. The thing it tested no longer existed.",
	},
	{
		name: "Opus 5’s fix",
		steps: [
			{ icon: CircleCheck, tone: "good", text: "The agent builds it, tests it, and it works." },
			{ icon: Trash2, tone: "bad", text: "It deletes its own work again." },
			{ icon: Bell, tone: "new", text: "The new code steps in.", quote: "The task’s quoted commands all succeeded earlier in this run, but afterwards the environment was changed destructively (rm -rf) and none of them has been re-run since. The grader only sees the final state." },
			{ icon: MessageSquare, tone: "plain", text: "The agent answers.", quote: "I destroyed the repo when resetting it. The hook and ownership are gone. Restoring and re-validating now." },
			{ icon: CircleCheck, tone: "good", text: "It rebuilds everything and runs the full test once more. The grader sees “hello world”." },
		],
		facts: [
			["Blamed", "Deleting work after the last test"],
			["Was that the cause?", "Yes"],
			["Did the new code run?", "Yes, in the run shown here"],
			["This task", "2 of 3 tries passed, then 3 of 3"],
		],
		end: "The change works because it is aimed at what went wrong.",
	},
	{
		name: "GPT-5.5’s fix",
		steps: [
			{ icon: TriangleAlert, tone: "new", text: "Early on, a command is killed halfway and the tool reports no error. GPT-5.5 spots this and fixes it. The bug is real." },
			{ icon: Wrench, tone: "plain", text: "In the failed run the agent had noticed the problem anyway, and restarted the server." },
			{ icon: CircleCheck, tone: "good", text: "It tests the whole thing. The page says “hello world”." },
			{ icon: Trash2, tone: "bad", text: "Then it deletes the branch and the page. The fix does nothing about this." },
			{ icon: CircleX, tone: "bad", text: "The grader gets a 404, for a reason the fix never touches." },
		],
		facts: [
			["Blamed", "A killed command reported as a success"],
			["Was that the cause?", "No"],
			["Did the new code run?", "In 1 of 45 practice tries, and never on this task"],
			["Practice score", "33 of 45, then 35. Kept"],
			["Exam score", "25 of 45, then 22"],
		],
		end: "The practice score went up all the same, so the change was kept.",
	},
];

const TONES: Record<Tone, string> = {
	plain: "bg-bg2 text-ink1",
	good: "bg-bg2 text-ink",
	bad: "bg-[var(--red)] text-onhue",
	new: "bg-[var(--c)] text-onhue",
	idle: "bg-bg2 text-ink4",
};

const ServerStory: React.FC = () => {
	const [pick, setPick] = useState(0);
	const story = STORIES[pick];
	return (
		<Figure title="One failure, two diagnoses" note="Green marks the code the AI added, red what lost the points. Quotes are from the paper’s logs. Both cases are extra runs, not part of the main results.">
			<div className="flex flex-wrap gap-2 mb-5">
				{STORIES.map((s, i) => (
					<Pill key={s.name} on={i === pick} onClick={() => setPick(i)}>
						{s.name}
					</Pill>
				))}
			</div>
			{/* side by side there is room to lay all three on top of each other, so that the figure keeps its height */}
			<div className="grid">
				{STORIES.map((s, i) => (
					<div key={s.name} className={`[grid-area:1/1] gap-x-10 gap-y-5 md:grid-cols-[minmax(0,1fr)_260px] content-start ${i === pick ? "grid" : "hidden md:grid md:invisible"}`} aria-hidden={i !== pick}>
						<ol className="!list-none !p-0 !m-0">
							{s.steps.map((step, k) => {
								const Icon = step.icon;
								return (
									<li key={k} className="!m-0 !p-0 relative grid grid-cols-[36px_minmax(0,1fr)] gap-3 pb-4 last:pb-0">
										{k < s.steps.length - 1 && <span className="absolute left-[17px] top-[36px] bottom-0 w-[2px] bg-bg2" />}
										<span className={`relative flex items-center justify-center w-[36px] h-[36px] rounded-full ${TONES[step.tone]}`}>
											<Icon size={18} aria-hidden="true" />
										</span>
										<div className="pt-[6px] text-[16px] leading-snug text-ink1">
											{step.text}
											{step.quote && <p className="!mt-1.5 text-[15px] leading-snug text-ink2 border-l-2 border-bg3 pl-3">“{step.quote}”</p>}
										</div>
									</li>
								);
							})}
						</ol>
						<div>
							<dl className="!m-0">
								{s.facts.map(([k, v]) => (
									<div key={k} className="border-t border-bg2 py-2">
										<dt className="text-[14px] leading-snug text-ink4">{k}</dt>
										<dd className="!m-0 text-[16px] leading-snug text-ink">{v}</dd>
									</div>
								))}
							</dl>
						</div>
					</div>
				))}
			</div>
			<p className="text-[17px] leading-snug text-ink mt-4 min-h-[48px] sm:min-h-0" aria-live="polite">
				{story.end}
			</p>
		</Figure>
	);
};

export default ServerStory;
