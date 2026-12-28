import PaperExperiment, { type Experiment } from "../PaperExperiment";

export const experiment: Experiment = {
  title: "Can the model still see the decisive tap?",
  input: "Hidden time slots out of twelve",
  range: [0, 12, 1],
  start: 6,
  metric: "Chance both clues disappear (%)",
  series: ["One continuous gap", "Scattered hidden slots"],
  caption: "Two adjacent clues are more likely to disappear together inside one long gap.",
  tips: [
    "Hide one slot and check that one clue always survives.",
    "At six hidden slots compare the chance of losing both clues.",
  ],
  run(x) {
    const n = 12;
    const first = x / n;
    const neighbour = Math.max(0, x - 1);
    return {
      inputs: { slots: n, hidden: x, first },
      intermediate: { adjacentPairs: neighbour, secondGivenFirst: neighbour / (n - 1) },
      values: [100 * neighbour / (n - 1), 100 * first * neighbour / (n - 1)],
    };
  },
};

export default function UiJepaSimulation() {
  return <PaperExperiment model={experiment} />;
}
