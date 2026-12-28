import { expect, test } from "bun:test";
import { readFileSync, existsSync } from "node:fs";
import type { Experiment } from "../src/components/react/PaperExperiment";
import { TOPICS } from "../src/lib/topics";
import { readEntries } from "./lib/entries";
import { experiment as mask } from "../src/components/react/simulations/UiJepaSimulation";
import { experiment as search } from "../src/components/react/simulations/GavelSimulation";
import { experiment as loss } from "../src/components/react/simulations/VJepa21Simulation";

test("each category has a local illustration and description", () => {
  for (const topic of Object.values(TOPICS)) {
    expect(existsSync(`public${topic.image}`), topic.label).toBe(true);
    expect(topic.description.length).toBeGreaterThan(0);
  }
});

test("each article walkthrough uses its chart's default example and valid slider range", async () => {
  for (const entry of readEntries()) {
    const source = readFileSync(entry.file, "utf8");
    if (!source.includes('executor="paper-example"')) continue;
    const { experiment }: { experiment: Experiment } = await import(
      `../src/components/react/simulations/${entry.simulation}Simulation.tsx`
    );
    expect(source, entry.slug).toContain(`model: "${entry.simulation}", x: ${experiment.start} }`);
    const [min, max, step] = experiment.range;
    expect(step).toBeGreaterThan(0);
    expect(experiment.start).toBeWithin(min, max);
    const count = (max - min) / step;
    expect(count).toBeCloseTo(Math.round(count));
    const results = Array.from({ length: Math.round(count) + 1 }, (_, i) =>
      experiment.run(min + i * step).values
    );
    expect(results.flat().every(Number.isFinite), entry.slug).toBe(true);
    expect(new Set(results.map(String)).size, entry.slug).toBeGreaterThan(1);
  }
});

test("a contiguous gap can hide more adjacent clue pairs than scattered masks", () => {
  expect(mask.run(1).values).toEqual([0, 0]);
  expect(mask.run(6).values[0]).toBeCloseTo(500 / 11);
  expect(mask.run(6).values[1]).toBeCloseTo(250 / 11);
  expect(mask.run(12).values).toEqual([100, 100]);
});

test("the two room search routes tie at a 70 percent hall probability", () => {
  expect(search.run(70).values).toEqual([5.5, 5.5]);
});

test("zero weight restores the masked loss, and each patch group has its own mean", () => {
  expect(loss.run(0).values).toEqual([2, 2]);
  expect(loss.run(0.5).values).toEqual([2, 3.5]);
});
