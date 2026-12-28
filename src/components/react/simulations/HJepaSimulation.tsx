import PaperExperiment, { type Experiment } from "../PaperExperiment";

export const experiment: Experiment = {
  title: "How far can a planner see?",
  input: "Predictions at one level",
  range: [1, 16, 1],
  start: 5,
  metric: "Span in base transitions",
  series: ["First level", "Third level"],
  caption: "With stride two at each boundary, the third level spans four base transitions per prediction.",
  tips: [
    "At one prediction inspect the span of each level.",
    "At eight predictions compare how much of a 32 step trip each covers.",
  ],
  run(x) {
    const stride = 2;
    const middle = x * stride;
    return {
      inputs: { predictions: x, stride },
      intermediate: { middle, effectiveStride: stride ** 2 },
      values: [x, middle * stride],
    };
  },
};

export default function HJepaSimulation() {
  return <PaperExperiment model={experiment} />;
}
