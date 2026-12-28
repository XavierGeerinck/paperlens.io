import PaperExperiment, { type Experiment } from "../PaperExperiment";

export const experiment: Experiment = {
  title: "Where does the hidden patch land?",
  input: "Patch angle",
  range: [-2, 2, 0.1],
  start: 1,
  metric: "Coordinate value",
  series: ["Horizontal coordinate", "Vertical coordinate"],
  caption: "The horizontal coordinate is even and the vertical one changes sign across zero.",
  tips: [
    "At zero the target sits at the nearest point to the origin.",
    "Compare opposite angles and check which coordinate changes sign.",
  ],
  run(x) {
    const positive = Math.exp(x);
    const negative = Math.exp(-x);
    return {
      inputs: { angle: x },
      intermediate: { positive, negative },
      values: [(positive + negative) / 2, (positive - negative) / 2],
    };
  },
};

export default function GraphJepaSimulation() {
  return <PaperExperiment model={experiment} />;
}
