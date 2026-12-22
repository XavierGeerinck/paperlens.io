import { expect, test } from "bun:test";
import { TOPIC_KEYS, claimOf, mainTopic, nameOf, plain, topicOf } from "../src/lib/topics";
import { readEntries } from "./lib/entries";

const entry = (over: Partial<Parameters<typeof claimOf>[0]>) => ({ title: "X", tags: [], ...over });

test("an entry without a claim falls back to the hook in its title", () => {
	expect(claimOf(entry({ title: "Malicious Thoughts: The Checkpoint Is the Malware" }))).toBe("The Checkpoint Is the Malware.");
	expect(claimOf(entry({ title: "Kona 1: Energy-Based Reasoning" }))).toBe("Kona 1: Energy-Based Reasoning.");
	expect(claimOf(entry({ title: "X", claim: "What if they could erase?" }))).toBe("What if they could erase?");
});

test("an entry without a topic is placed by its tags, and never fails the page", () => {
	expect(topicOf(entry({ tags: ["Robot Policies"] }))).toBe("robots");
	expect(topicOf(entry({ tags: ["KV Cache"] }))).toBe("memory");
	expect(topicOf(entry({ tags: ["Robot Policies"], topic: "safety" }))).toBe("safety");
	expect(topicOf(entry({ tags: ["Robot Policies"], topic: "nonsense" }))).toBe("robots");
	expect(TOPIC_KEYS).toContain(topicOf(entry({ tags: ["Something new"] })));
});

test("small helpers", () => {
	expect(nameOf("Fermata: Robot Policies Know What to Do, Not When")).toBe("Fermata");
	expect(plain("$O(1)$ lookup")).toBe("O(1) lookup");
	expect(mainTopic([entry({ topic: "chips" }), entry({ topic: "models" }), entry({ topic: "models" })])).toBe("models");
});

test("every published claim is one the build would accept", () => {
	for (const e of readEntries()) {
		if (!e.claim) continue;
		expect(e.claim, e.slug).toMatch(/[.?!]$/);
		expect(e.claim, e.slug).not.toMatch(/[—–$*_`]/);
		expect(e.claim.split(/\s+/).length, e.slug).toBeLessThanOrEqual(18);
	}
});
