import PaperExperiment, { type Experiment } from "../PaperExperiment";

export const experiment: Experiment = {
  title: "Which memory should come back?",
  input: "Facts in the longer memory",
  range: [4, 24, 1],
  start: 8,
  metric: "Relevance score",
  series: ["Four facts with one match", "Longer memory with two matches"],
  caption: "A long memory earns credit for detail but loses relevance when most facts are unrelated.",
  tips: [
    "Start with four facts to isolate the extra match.",
    "Try sixteen facts and look for the tie.",
  ],
  run(x) {
    const fraction = 2 / x;
    const weight = Math.log2(x);
    return {
      inputs: { facts: x, matches: 2 },
      intermediate: { fraction, weight },
      values: [Math.log2(4) / 4, fraction * weight],
    };
  },
};

export default function AriGraphSimulation() {
  return <PaperExperiment model={experiment} />;
}
