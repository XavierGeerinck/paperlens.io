import PaperExperiment, { type Experiment } from "../PaperExperiment";

export const experiment: Experiment = {
  title: "Which proposed relationships count?",
  input: "Similarity threshold (%)",
  range: [80, 100, 1],
  start: 94,
  stepped: true,
  metric: "Score from zero to one",
  series: ["Precision", "Recall"],
  caption: "A stricter cutoff can discard a true relationship along with the false ones.",
  tips: [
    "Start at 80 to accept every proposal.",
    "Move from 94 to 96 and see which score changes first.",
  ],
  run(x) {
    const scores = [99, 97, 95, 92, 88, 82];
    const correct = [true, true, false, true, false, false];
    const kept = correct.filter((_, i) => scores[i] >= x);
    const hits = kept.filter(Boolean).length;
    return {
      inputs: { threshold: x, scores },
      intermediate: { accepted: kept.length, hits, reference: 4 },
      values: [kept.length ? hits / kept.length : 0, hits / 4],
    };
  },
};

export default function OntoEKGSimulation() {
  return <PaperExperiment model={experiment} />;
}
