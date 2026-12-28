import PaperExperiment, { type Experiment } from "../PaperExperiment";

export const experiment: Experiment = {
  title: "Where should the robot look first?",
  input: "Chance the key is in the hall (%)",
  range: [0, 100, 5],
  start: 65,
  metric: "Expected travel distance (m)",
  series: ["Kitchen first", "Hall first"],
  caption: "A shorter first walk can lose when the key is likely to be farther away.",
  tips: [
    "Set the hall probability to zero to isolate the first trip.",
    "At 70 percent, compare the cost of a wasted visit.",
  ],
  run(x) {
    const hall = x / 100;
    const between = 5;
    const secondFromKitchen = between * hall;
    const secondFromHall = between * (1 - hall);
    return {
      inputs: { hall, kitchen: 1 - hall, between },
      intermediate: { secondFromKitchen, secondFromHall },
      values: [2 + secondFromKitchen, 4 + secondFromHall],
    };
  },
};

export default function GavelSimulation() {
  return <PaperExperiment model={experiment} />;
}
