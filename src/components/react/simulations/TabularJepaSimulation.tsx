import PaperExperiment, { type Experiment } from "../PaperExperiment";

export const experiment: Experiment = {
  title: "What did the hidden cell contribute?",
  input: "Shared context feature",
  range: [0, 10, 0.5],
  start: 4,
  metric: "First feature before normalisation",
  series: ["Full table", "Full minus masked"],
  caption: "Both passes contain the shared signal, so subtraction removes it from the target.",
  tips: [
    "At zero, both targets share the same first coordinate.",
    "Increase the context to 8 and inspect the unchanged difference.",
  ],
  run(x) {
    const masked = [x, 1, 3];
    const full = [x + 2, 0, 3];
    const delta = full.map((value, i) => value - masked[i]);
    return {
      inputs: { full, masked },
      intermediate: { delta },
      values: [full[0], delta[0]],
    };
  },
};

export default function TabularJepaSimulation() {
  return <PaperExperiment model={experiment} />;
}
