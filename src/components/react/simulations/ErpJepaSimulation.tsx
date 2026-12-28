import PaperExperiment, { type Experiment } from "../PaperExperiment";

export const experiment: Experiment = {
  title: "Which click comes closest to the goal?",
  input: "Target stock feature",
  range: [0, 10, 0.25],
  start: 7,
  metric: "Squared distance to goal",
  series: ["Save draft", "Submit order"],
  caption: "The lower curve wins because a smaller distance means a closer match to the requested record.",
  tips: [
    "At 2, the draft already matches the goal.",
    "Move past 5 and watch which action is closer.",
  ],
  run(x) {
    const predictions = [2, 8];
    const [draft, submit] = predictions.map((p) => p - x);
    return {
      inputs: { goal: x, predictions },
      intermediate: { draft, submit },
      values: [draft ** 2, submit ** 2],
    };
  },
};

export default function ErpJepaSimulation() {
  return <PaperExperiment model={experiment} />;
}
