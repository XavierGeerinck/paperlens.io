import PaperExperiment, { type Experiment } from "../PaperExperiment";

export const experiment: Experiment = {
  title: "When did the box move?",
  input: "Time of the question (minutes)",
  range: [0, 12, 1],
  start: 9,
  stepped: true,
  metric: "Number of possible locations",
  series: ["All places mentioned so far", "Latest known location"],
  caption: "Past observations stay useful even though only one place is current in this example.",
  tips: [
    "Stop at minute 3 before the first move.",
    "At minute 9 inspect the three places that an unordered search would return.",
  ],
  run(x) {
    const events = [0, 4, 8, 11];
    const places = ["desk", "shelf", "cart", "desk"];
    const seen = places.filter((_, i) => events[i] <= x);
    return {
      inputs: { minute: x, events },
      intermediate: { history: seen.join(" → "), latest: seen[seen.length - 1] },
      values: [new Set(seen).size, 1],
    };
  },
};

export default function DavisSimulation() {
  return <PaperExperiment model={experiment} />;
}
