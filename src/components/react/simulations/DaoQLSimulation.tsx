import PaperExperiment, { type Experiment } from "../PaperExperiment";

export const experiment: Experiment = {
  title: "Does the order of edits matter?",
  input: "New capacity in seats",
  range: [6, 24, 1],
  start: 10,
  metric: "Remaining seats",
  series: ["Set then add two", "Add two then set"],
  caption: "The assignment discards any earlier increase to capacity.",
  tips: [
    "Set capacity to 10 and compare the two remaining counts.",
    "Try 20 and check whether the gap changes.",
  ],
  run(x) {
    const booked = 6;
    const setFirst = x + 2;
    const addFirst = x;
    return {
      inputs: { booked, capacity: x, increase: 2 },
      intermediate: { setFirst, addFirst },
      values: [setFirst - booked, addFirst - booked],
    };
  },
};

export default function DaoQLSimulation() {
  return <PaperExperiment model={experiment} />;
}
