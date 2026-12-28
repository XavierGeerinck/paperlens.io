import PaperExperiment, { type Experiment } from "../PaperExperiment";

export const experiment: Experiment = {
  title: "Which orders can the model see?",
  input: "Prediction day",
  range: [0, 10, 1],
  start: 4,
  stepped: true,
  metric: "Cumulative spending (euros)",
  series: ["All linked orders", "Orders by cutoff"],
  caption: "A later order belongs in the history only once the prediction date reaches it.",
  tips: [
    "Compare days 4 and 5 to see a purchase enter the snapshot.",
    "At day 10 both sums should agree.",
  ],
  run(x) {
    const days = [1, 3, 5, 9];
    const orders = [20, 10, 50, 20];
    const visible = orders.filter((_, i) => days[i] <= x);
    const sum = (rows: number[]) => rows.reduce((a, b) => a + b, 0);
    return {
      inputs: { day: x, days, orders },
      intermediate: { visible, excluded: orders.length - visible.length },
      values: [sum(orders), sum(visible)],
    };
  },
};

export default function KumoRFM2Simulation() {
  return <PaperExperiment model={experiment} />;
}
