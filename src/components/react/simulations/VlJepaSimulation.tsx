import PaperExperiment, { type Experiment } from "../PaperExperiment";

export const experiment: Experiment = {
  title: "Which moments belong together?",
  input: "Middle feature value",
  range: [0, 10, 0.25],
  start: 3,
  metric: "Increase in squared error",
  series: ["Merge with earlier moment", "Merge with later moment"],
  caption: "The cheaper adjacent merge preserves more of the difference between events.",
  tips: [
    "At 2 try grouping the middle moment with the first.",
    "At 5 the two possible merges cost the same.",
  ],
  run(x) {
    const left = x ** 2;
    const right = (10 - x) ** 2;
    return {
      inputs: { features: [0, x, 10] },
      intermediate: { left, right, weight: 0.5 },
      values: [0.5 * left, 0.5 * right],
    };
  },
};

export default function VlJepaSimulation() {
  return <PaperExperiment model={experiment} />;
}
