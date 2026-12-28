import PaperExperiment, { type Experiment } from "../PaperExperiment";

export const experiment: Experiment = {
  title: "What survives random dropping?",
  input: "Patch tokens dropped (%)",
  range: [0, 99, 1],
  start: 95,
  metric: "Share of full view (%)",
  series: ["Tokens retained", "Possible ordered pairs retained"],
  caption: "The number of possible token pairs shrinks with the square of the sequence length.",
  tips: [
    "Drop half the patches and compare the two percentages.",
    "At 95 percent, check how few pairs are left.",
  ],
  run(x) {
    const original = 3136;
    const retained = Math.round(original * (1 - x / 100));
    const ratio = retained / original;
    return {
      inputs: { original, droppedPercent: x },
      intermediate: { retained, pairs: retained ** 2 },
      values: [100 * ratio, 100 * ratio ** 2],
    };
  },
};

export default function LeVJepaSimulation() {
  return <PaperExperiment model={experiment} />;
}
