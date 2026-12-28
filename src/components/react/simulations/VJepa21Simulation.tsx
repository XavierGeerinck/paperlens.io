import PaperExperiment, { type Experiment } from "../PaperExperiment";

export const experiment: Experiment = {
  title: "How much do visible patches count?",
  input: "Visible patch weight",
  range: [0, 1, 0.05],
  start: 0.5,
  metric: "Training loss (feature units)",
  series: ["Masked patches only", "Both sets of patches"],
  caption: "At fixed prediction errors, the visible weight controls how much the second term contributes.",
  tips: [
    "Start at zero to recover the masked loss.",
    "At one compare the two sets of mean errors.",
  ],
  run(x) {
    const hidden = [1, 3];
    const visible = [1, 2, 3, 6];
    const mean = (a: number[]) => a.reduce((s, v) => s + v, 0) / a.length;
    return {
      inputs: { hidden, visible, weight: x },
      intermediate: { maskedMean: mean(hidden), contextMean: mean(visible) },
      values: [mean(hidden), mean(hidden) + x * mean(visible)],
    };
  },
};

export default function VJepa21Simulation() {
  return <PaperExperiment model={experiment} />;
}
