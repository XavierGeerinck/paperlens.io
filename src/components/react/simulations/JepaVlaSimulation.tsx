import PaperExperiment, { type Experiment } from "../PaperExperiment";

export const experiment: Experiment = {
  title: "When does a video cue help?",
  input: "Strength of video update (%)",
  range: [0, 100, 5],
  start: 60,
  metric: "Absolute error in one feature",
  series: ["Original feature", "After video update"],
  caption: "A correction pointing in the right direction can still go too far.",
  tips: [
    "Close the gate and compare the two paths.",
    "Try 60 percent and then 100 percent to see the overshoot.",
  ],
  run(x) {
    const base = 0.2;
    const target = 0.8;
    const update = x / 100;
    return {
      inputs: { base, target, gate: x / 100, video: 1 },
      intermediate: { update, fused: base + update },
      values: [Math.abs(base - target), Math.abs(base + update - target)],
    };
  },
};

export default function JepaVlaSimulation() {
  return <PaperExperiment model={experiment} />;
}
