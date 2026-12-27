/**
 * The numbers behind the RSIBench figures. From arXiv:2612.41450 and the data
 * file of its project page, https://rsigym.org/study-data.js. Scores and changes
 * are percent and percentage points on the held-out tasks, unless said otherwise.
 */

export const DOMAINS = ["Terminal", "Environment", "Software", "Science"] as const;

export interface Run {
	before: number;
	after: number;
	/** the published change, which the paper rounds on its own */
	lift: number;
	/** the rounds whose change was kept */
	kept: number[];
	/** the parts of the harness those kept changes touched */
	parts: string[];
}
export interface Model {
	name: string;
	/** over all 50 held-out tasks */
	before: number;
	after: number;
	lift: number;
	runs: [Run, Run, Run, Run];
}

const run = (before: number, after: number, lift = 0, kept: number[] = [], parts: string[] = []): Run => ({ before, after, lift, kept, parts });

/** a change in points, to one decimal; 7.05 is stored a hair below itself, and toFixed would make it 7.0 */
export const signed = (v: number) => `${v > 0 ? "+" : v < 0 ? "−" : ""}${(Math.round(Math.abs(v) * 10) / 10).toFixed(1)}`;

/** Table 2, best overall change first */
export const MODELS: Model[] = [
	{
		name: "Claude Opus 5",
		before: 36.42,
		after: 44.75,
		lift: 8.33,
		runs: [
			run(33.33, 42.22, 8.89, [2], ["Coding Session"]),
			run(34.73, 38.05, 3.32, [1, 2, 5], ["Tool Runtime", "Coding Session"]),
			run(66.67, 79.17, 12.5, [3], ["Coding Session"]),
			run(22.22, 33.33, 11.11, [2], ["Tool Runtime"]),
		],
	},
	{
		name: "Kimi K3",
		before: 21.24,
		after: 28.29,
		lift: 7.05,
		runs: [
			run(20, 20),
			run(10.81, 20.98, 10.17, [1, 3, 5], ["Coding Session"]),
			run(50, 58.33, 8.33, [4], ["Agent Loop"]),
			run(16.67, 27.78, 11.11, [1, 3], ["Prompt", "Agent Loop", "Coding Session"]),
		],
	},
	{
		name: "GLM-5.3",
		before: 31.3,
		after: 34.74,
		lift: 3.44,
		runs: [
			run(35.56, 35.56),
			run(15.44, 22.46, 7.02, [3, 4, 5], ["Coding Session", "Tool Runtime", "Compaction"]),
			run(58.33, 58.33),
			run(27.78, 33.33, 5.56, [1], ["Tool Runtime"]),
		],
	},
	{
		name: "DeepSeek V4 Pro",
		before: 31.89,
		after: 34.56,
		lift: 2.67,
		runs: [run(33.33, 42.22, 8.89, [1], ["Tool Runtime"]), run(21.86, 21.86), run(50, 50), run(30.56, 30.56)],
	},
	{
		name: "Claude Opus 4.8",
		before: 33.17,
		after: 35.61,
		lift: 2.44,
		runs: [
			run(28.89, 28.89, 0, [1], ["Provider Runtime"]),
			run(30.57, 29.82, -0.76, [5], ["Provider Runtime"]),
			run(70.83, 70.83),
			run(16.67, 27.78, 11.11, [1], ["Prompt Loader"]),
		],
	},
	{
		name: "GPT-5.6-Sol",
		before: 31.39,
		after: 33.17,
		lift: 1.78,
		runs: [
			run(51.11, 53.33, 2.22, [2, 3], ["Prompt"]),
			run(26.86, 26.12, -0.74, [1], ["Prompt"]),
			run(50, 54.17, 4.17, [4], ["Prompt"]),
			run(0, 2.78, 2.78, [2], ["Prompt"]),
		],
	},
	{
		name: "GPT-5.5",
		before: 29.36,
		after: 29.91,
		lift: 0.55,
		runs: [
			run(42.22, 46.67, 4.44, [1, 3], ["Agent Loop", "Tool Runtime"]),
			run(26.78, 26.38, -0.4, [1, 4], ["Prompt", "Tool Runtime"]),
			run(37.5, 45.83, 8.33, [4, 5], ["Tool Runtime", "Rules"]),
			run(11.11, 2.78, -8.33, [4], ["Prompt Loader"]),
		],
	},
];

const RUNS = ["Agent Loop", "Coding Session", "Tool Runtime"];
const TOLD = ["Prompt", "Prompt Loader"];
export type PartKind = "runs" | "told" | "other";
/** the paper's own split: only execution modules, only prompt modules, or anything else */
export const kindOf = (r: Run): PartKind | null =>
	!r.kept.length ? null : r.parts.every((p) => RUNS.includes(p)) ? "runs" : r.parts.every((p) => TOLD.includes(p)) ? "told" : "other";

/**
 * The untouched harness on the same 15 held-out Terminal tasks, in separate
 * runs: the starts of the eight single-surface runs (Table 12), and of the
 * 30-round run where there was one. The start of the main run is in MODELS.
 */
export const RETESTS: { name: string; scores: number[] }[] = [
	{ name: "DeepSeek V4 Pro", scores: [33.33, 31.11, 31.11, 35.56, 35.56, 35.56, 33.33, 33.33] },
	{ name: "GLM-5.3", scores: [44.44, 35.56, 44.44, 46.67, 35.56, 35.56, 37.78, 31.11] },
	{ name: "GPT-5.6-Sol", scores: [51.11, 46.67, 55.56, 55.56, 48.89, 53.33, 51.11, 60, 48.89] },
	{ name: "Claude Opus 5", scores: [46.67, 53.33, 60, 53.33, 62.22, 57.78, 66.67, 64.44, 66.67] },
];

/** GPT-5.6-Sol's 30 Terminal rounds (Table 13): practice score of each candidate, and the gate's answer */
export type RoundVerdict = "kept" | "screened" | "broke" | "few" | "lower";
export const THIRTY_START = 71.11;
export const THIRTY: [number, RoundVerdict][] = [
	[71.11, "lower"],
	[66.67, "broke"],
	[75.56, "kept"],
	[80, "kept"],
	[80, "lower"],
	[66.67, "screened"],
	[75.56, "lower"],
	[77.78, "broke"],
	[73.33, "screened"],
	[66.67, "screened"],
	[75.56, "broke"],
	[77.78, "broke"],
	[68.89, "broke"],
	[77.78, "lower"],
	[75.56, "broke"],
	[80, "broke"],
	[60, "screened"],
	[77.78, "lower"],
	[73.33, "screened"],
	[60, "screened"],
	[75.56, "broke"],
	[80, "broke"],
	[71.11, "broke"],
	[60, "screened"],
	[68.89, "broke"],
	[75.56, "broke"],
	[75.56, "few"],
	[60, "screened"],
	[53.33, "screened"],
	[73.33, "broke"],
];

/**
 * The 18 editable parts of the Pi harness (Table 6), with the number of the
 * study's 140 rounds that rewrote each one and how many of those were kept
 * (Figure 7). A change can touch several parts. The five groups are ours.
 */
export interface Part {
	name: string;
	tried: number;
	kept: number;
	does: string;
}
const part = (name: string, tried: number, kept: number, does: string): Part => ({ name, tried, kept, does });
export const HARNESS: { name: string; parts: Part[] }[] = [
	{
		name: "What it is told",
		parts: [
			part("Prompt", 23, 7, "Standing instructions the model reads before every job."),
			part("Prompt Loader", 9, 2, "Finds the instructions and puts them in order."),
			part("Skills", 8, 0, "Packaged know-how for certain kinds of work."),
			part("Rules", 6, 1, "Policies and limits, added in pieces."),
			part("Skill Loader", 0, 0, "Finds the skills and loads the right ones."),
		],
	},
	{
		name: "How it works through a job",
		parts: [
			part("Agent Loop", 23, 3, "Decides whether to take another turn, try again or stop."),
			part("Coding Session", 17, 9, "Runs the job from start to finish. It can add a message along the way."),
			part("Harness Runtime", 10, 0, "Puts all the parts together and starts them."),
			part("Workflow", 0, 0, "Roles and ready-made commands for bigger jobs."),
		],
	},
	{
		name: "What it can do",
		parts: [
			part("Tool Runtime", 37, 9, "Runs the tools: the command line, reading files, editing files."),
			part("Hooks", 0, 0, "Small scripts that run by themselves at set moments."),
			part("MCP", 0, 0, "Connects outside tools and services."),
			part("Extension Runtime", 0, 0, "Loads add-ons."),
		],
	},
	{
		name: "What it remembers",
		parts: [
			part("Compaction", 4, 1, "Sums up a long conversation so that it still fits."),
			part("Observation", 3, 0, "Decides how much of a tool’s output the model gets to read."),
			part("Context", 0, 0, "Builds the exact history that is sent to the model."),
			part("Session Storage", 0, 0, "Saves the session so that it can be picked up later."),
		],
	},
	{
		name: "How it reaches the model",
		parts: [part("Provider Runtime", 13, 2, "Sends requests to the model’s servers and handles their errors.")],
	},
];
