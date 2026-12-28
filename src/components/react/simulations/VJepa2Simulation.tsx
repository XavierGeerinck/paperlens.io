import PaperExperiment, { type Experiment } from "../PaperExperiment";

export const experiment: Experiment = {
  title: "Which reach fits the goal image?",
  input: "Goal feature",
  range: [0, 10, 0.25],
  start: 7,
  metric: "Sum of absolute differences",
  series: ["Short reach", "Long reach"],
  caption: "The preferred action changes where the two predicted outcomes are equally distant from the goal.",
  tips: [
    "At 2 compare the cost of the extra movement.",
    "At 8 check why the longer reach still has a nonzero cost.",
  ],
  run(x) {
    const goal = [x, 1];
    const short = [2, 1];
    const long = [8, 2];
    const distance = (v: number[]) => v.map((n, i) => Math.abs(n - goal[i]));
    const sum = (v: number[]) => v.reduce((a, b) => a + b, 0);
    return {
      inputs: { goal, short, long },
      intermediate: { short: distance(short), long: distance(long) },
      values: [sum(distance(short)), sum(distance(long))],
    };
  },
};

export default function VJepa2Simulation() {
  return <PaperExperiment model={experiment} />;
}
