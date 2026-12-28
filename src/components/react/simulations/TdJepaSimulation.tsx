import PaperExperiment, { type Experiment } from "../PaperExperiment";

export const experiment: Experiment = {
  title: "How much of tomorrow counts?",
  input: "Discount factor",
  range: [0, 0.99, 0.01],
  start: 0.9,
  metric: "Predicted feature total",
  series: ["One transition", "With continuation"],
  caption: "The continuation contributes in proportion to the discount factor.",
  tips: [
    "Move the discount to zero to recover a one-step target.",
    "Try 0.9 and check how much of the estimate comes from the future.",
  ],
  run(x) {
    const immediate = 2;
    const continuation = 5;
    const discounted = x * continuation;
    return {
      inputs: { immediate, continuation, discount: x },
      intermediate: { discounted },
      values: [immediate, immediate + discounted],
    };
  },
};

export default function TdJepaSimulation() {
  return <PaperExperiment model={experiment} />;
}
