import PaperExperiment, { type Experiment } from "../PaperExperiment";

export const experiment: Experiment = {
  title: "How can a batch reveal collapse?",
  input: "Distance from zero",
  range: [0, 3, 0.05],
  start: 0.9,
  metric: "Squared discrepancy at one frequency",
  series: ["Collapsed batch", "Two symmetric points"],
  caption: "A single frequency can accept two points that look nothing like a bell curve.",
  tips: [
    "Start at zero to collapse the batch.",
    "Near 0.9 the error almost vanishes even with only two distinct points.",
  ],
  run(x) {
    const target = Math.exp(-0.5);
    const cosine = Math.cos(x);
    return {
      inputs: { projection: [-x, x], frequency: 1 },
      intermediate: { cosine, target },
      values: [(1 - target) ** 2, (cosine - target) ** 2],
    };
  },
};

export default function LeJepaSimulation() {
  return <PaperExperiment model={experiment} />;
}
