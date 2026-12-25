/**
 * A game with two parts: skill, where more is always better, and style, where
 * every choice has a counter. Any two-player zero-sum game splits this way
 * (Balduzzi et al. 2019, arXiv:1901.08106); the style half used here is their
 * "disc game", a smooth rock-paper-scissors.
 *
 * Nobody moves the players by hand. Each version follows the slope of its own
 * win rate against whoever its training method makes it play.
 */
import { rng } from "./NestedLoops";

export interface Player {
	/** height: transitive, unlimited */
	skill: number;
	/** a point in the unit disc: the angle is the style, the radius how far it commits to it */
	x: number;
	y: number;
}

export type Method = "self" | "past" | "league";
export const VERSIONS = 40;
const STEPS = 24;
const SKILL_RATE = 0.11;
/** a new style takes longer to learn than a sharper version of the old one */
const STYLE_RATE = 0.055;
/** an exploiter trains against one opponent only, and is the weaker player overall */
const EXPLOITER_LAG = 0.6;
/** log-odds that separate the best counter from an even game, when rock-paper-scissors is at 100% */
export const FULL_CIRCLE = 4;

const sigmoid = (z: number) => 1 / (1 + Math.exp(-z));

/** positive when a is favoured; `circle` is how much of the game is rock-paper-scissors */
export const edge = (a: Player, b: Player, circle: number) => a.skill - b.skill + circle * (a.x * b.y - a.y * b.x);
export const beats = (a: Player, b: Player, circle: number) => sigmoid(edge(a, b, circle));

function clip(p: Player): Player {
	const r = Math.hypot(p.x, p.y);
	return r > 1 ? { ...p, x: p.x / r, y: p.y / r } : p;
}

type Mix = [Player, number][];

/** climbs the slope of the expected win rate against a fixed mix of opponents */
function train(from: Player, mix: Mix, circle: number, learnsSkill: boolean, steps = STEPS): Player {
	const total = mix.reduce((n, [, w]) => n + w, 0) || 1;
	let me = from;
	for (let i = 0; i < steps; i++) {
		let ds = 0;
		let dx = 0;
		let dy = 0;
		for (const [them, w] of mix) {
			const p = beats(me, them, circle);
			// a game that is already won or lost for certain teaches nothing
			const signal = (w / total) * p * (1 - p);
			ds += signal;
			dx += signal * circle * them.y;
			dy -= signal * circle * them.x;
		}
		me = clip({ skill: me.skill + (learnsSkill ? SKILL_RATE * ds : 0), x: me.x + STYLE_RATE * dx, y: me.y + STYLE_RATE * dy });
	}
	return me;
}

export interface Run {
	versions: Player[];
	exploiters: Player[];
	/** for each version: its lowest win rate against any earlier version, and which one that was */
	worst: { rate: number; by: number }[];
	/** for each version: its win rate against an equally skilled player with the ideal counter-style */
	counter: number[];
}

export function play(method: Method, circle: number, seed: number, withExploiters = true): Run {
	const random = rng(seed);
	const angle = random() * Math.PI * 2;
	const wobble = () => (random() - 0.5) * 0.12;
	const versions: Player[] = [{ skill: 0, x: Math.cos(angle) * 0.35, y: Math.sin(angle) * 0.35 }];
	const exploiters: Player[] = [];

	while (versions.length < VERSIONS) {
		const me = versions[versions.length - 1];
		let mix: Mix;
		if (method === "self") mix = [[me, 1]];
		else if (method === "past") mix = versions.map((v) => [v, 1]);
		else {
			// prioritised: opponents it still loses to come up most often
			const pool = [...versions.slice(0, -1), ...exploiters].map((v): [Player, number] => [v, (1 - beats(me, v, circle)) ** 2]);
			const sum = pool.reduce((n, [, w]) => n + w, 0) || 1;
			mix = [[me, 0.5], ...pool.map(([v, w]): [Player, number] => [v, (0.5 * w) / sum])];
		}
		const next = train(me, mix, circle, true);
		versions.push(clip({ ...next, x: next.x + wobble(), y: next.y + wobble() }));

		if (method === "league" && withExploiters) {
			const target = versions[versions.length - 1];
			const a = random() * Math.PI * 2;
			const fresh = { skill: target.skill - EXPLOITER_LAG, x: Math.cos(a) * 0.35, y: Math.sin(a) * 0.35 };
			exploiters.push(train(fresh, [[target, 1]], circle, false, STEPS * 4));
		}
	}

	const worst = versions.map((v, i) => {
		let rate = 1;
		let by = -1;
		for (let j = 0; j < i; j++) {
			const p = beats(v, versions[j], circle);
			if (p < rate) {
				rate = p;
				by = j;
			}
		}
		return { rate, by };
	});
	return { versions, exploiters, worst, counter: versions.map((v) => sigmoid(-circle * Math.hypot(v.x, v.y))) };
}
