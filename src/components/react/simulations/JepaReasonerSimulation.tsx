import PaperExperiment, { type Experiment } from "../PaperExperiment";

export const experiment: Experiment = {
  title: "Where can a writing error travel?",
  input: "Error in the written number",
  range: [0, 8, 0.5],
  start: 3,
  metric: "Absolute error in next internal value",
  series: ["Read the output back", "Keep internal state"],
  caption: "Only the path that reads its written answer receives the injected error.",
  tips: [
    "Start at zero to compare the paths without a mistake.",
    "Try 3 and trace the error through a doubling step.",
  ],
  run(x) {
    const state = 5;
    const written = state + x;
    const coupled = written * 2;
    const separate = state * 2;
    return {
      inputs: { state, written },
      intermediate: { coupled, separate, reference: 10 },
      values: [Math.abs(coupled - 10), Math.abs(separate - 10)],
    };
  },
};

export default function JepaReasonerSimulation() {
  return <PaperExperiment model={experiment} />;
}
