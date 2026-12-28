import PaperExperiment, { type Experiment } from "../PaperExperiment";

export const experiment: Experiment = {
  title: "Who placed the orders?",
  input: "Preference for the matching group (%)",
  range: [0, 100, 5],
  start: 80,
  metric: "Expected links from 100 orders",
  series: ["Other group", "Matching group"],
  caption: "Changing a link probability changes the structure even with both table sizes fixed.",
  tips: [
    "At 50 the customer groups look equally attractive.",
    "At 90 count how many orders still cross the boundary.",
  ],
  run(x) {
    const p = x / 100;
    const total = 100;
    return {
      inputs: { orders: total, preference: p },
      intermediate: { other: 1 - p, matching: p },
      values: [total * (1 - p), total * p],
    };
  },
};

export default function PluRelSimulation() {
  return <PaperExperiment model={experiment} />;
}
