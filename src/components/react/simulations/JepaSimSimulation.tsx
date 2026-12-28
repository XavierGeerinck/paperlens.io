import PaperExperiment, { type Experiment } from "../PaperExperiment";

export const experiment: Experiment = {
  title: "Where does the time go?",
  input: "Shared planning time per step (ms)",
  range: [0, 1000, 25],
  start: 100,
  metric: "Total time per step (ms)",
  series: ["Rendered observations", "Predicted features"],
  caption: "Shared planning work reduces the relative speed advantage of faster observations.",
  tips: [
    "Set planning time to zero to isolate the observation paths.",
    "Add 500 milliseconds and compare total time per step.",
  ],
  run(x) {
    const render = 324;
    const encode = 37;
    const predict = 45;
    return {
      inputs: { render, encode, predict, planning: x },
      intermediate: { rendered: render + encode, predicted: predict },
      values: [render + encode + x, predict + x],
    };
  },
};

export default function JepaSimSimulation() {
  return <PaperExperiment model={experiment} />;
}
