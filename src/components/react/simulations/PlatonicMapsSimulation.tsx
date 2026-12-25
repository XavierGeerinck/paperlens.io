import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { Hand, Pause, Play, RotateCw, Shuffle } from "lucide-react";
import { useSimulation } from "../../../hooks/useSimulation";
import { Key, Pill, useWidth } from "../figures/parts";
import { SchematicButton } from "../SketchElements";
import { rng } from "./NestedLoops";
import { FACES, LINKS, type M3, NAMED, type Pairs, SCENES, STILL, STYLES, type V3, about, axisAngle, compose, dotOf, meet, mismatch, sceneShare, shared, turn } from "./PlatonicWorld";

// ---------------------------------------------------------------------------
// Two AIs learn the same 20 scenes, one from photos and one from captions, and
// never meet. Their maps are then laid on top of each other.
//
// Every dot is placed by the training in PlatonicWorld.ts. The only thing drawn
// for effect is a dot that starts very far out, which is moved in for the first
// few rounds so that it stays on the stage.
// ---------------------------------------------------------------------------

const TICK = 33;
const ROUNDS = 40;
/** the running order, in seconds */
const LEARN = 6.5;
const JOIN = LEARN + 1.4;
const TURN = JOIN + 1.3;
const DONE = TURN + 2.6;
/** it keeps turning for a while when it is finished, then rests */
const REST = DONE + 16;
const TILT = 0.36;

const RECIPES: Record<Pairs, { name: string; halves: [string, string]; does: string }> = {
	good: {
		name: "Two people’s captions",
		halves: ["a dog runs on the beach", "a puppy plays by the sea"],
		does: "Two people describe the same scene, or a related one. All the captions have in common is the scene.",
	},
	bad: {
		name: "Pieces of one caption",
		halves: ["a dog runs", "on the beach"],
		does: "One caption is cut up. The pieces share the scene, and also the way that person writes.",
	},
};

const clamp = (v: number) => Math.min(1, Math.max(0, v));
const smooth = (v: number) => {
	const t = clamp(v);
	return t * t * (3 - 2 * t);
};
const between = (a: V3, b: V3, t: number): V3 => [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t];
const middle = (map: V3[], scene: number): V3 => {
	const sum: V3 = [0, 0, 0];
	for (let s = 0; s < STYLES; s++) for (let a = 0; a < 3; a++) sum[a] += map[dotOf(scene, s)][a] / STYLES;
	return sum;
};
const undo = (m: M3): M3 => [0, 1, 2].map((i) => [m[0][i], m[1][i], m[2][i]]) as M3;
const percent = (v: number) => `${Math.round(v * 100)}%`;

interface State extends Record<string, unknown> {
	clock: number;
	yaw: number;
}
const INITIAL: State = { clock: 0, yaw: -0.5 };
const FINISHED: State = { clock: REST, yaw: 0.4 };

const Stat: React.FC<{ label: string; value: string; children?: React.ReactNode }> = ({ label, value, children }) => (
	<div className="min-w-0">
		<p className="flex items-end justify-between gap-3 text-[15px] leading-tight text-ink2">
			<span>{label}</span>
			<b className="font-heading font-normal text-[34px] leading-[0.85] text-ink tabular-nums">{value}</b>
		</p>
		{children}
	</div>
);

const PlatonicMapsSimulation: React.FC = () => {
	const [pairs, setPairs] = useState<Pairs>("good");
	const [seed, setSeed] = useState(7);
	/** how the text map lies before it is turned to fit */
	const [from, setFrom] = useState<M3>(STILL);
	const [byHand, setByHand] = useState(false);
	const [ref, width] = useWidth<HTMLDivElement>(1000);
	const drag = useRef<{ x: number; at: V3 } | null>(null);
	const goes = useRef(0);

	const onTick = useCallback(
		(s: State) => ({ clock: Math.min(REST, s.clock + TICK / 1000), yaw: drag.current ? s.yaw : s.yaw + 0.0075 }),
		[],
	);
	const { state, isRunning, epoch, start, stop, update } = useSimulation<State>({ initialState: INITIAL, tickRate: TICK, onTick });
	const untouched = !isRunning && epoch === 0 && state.clock === 0 && !byHand;
	const { clock, yaw } = untouched ? FINISHED : state;

	useEffect(() => {
		if (isRunning && state.clock >= REST) stop();
	}, [isRunning, state.clock, stop]);

	// --- the two maps, as far as they have learned ---------------------------
	const { photos, texts, fit } = useMemo(() => meet(seed, pairs, ROUNDS), [seed, pairs]);
	const round = ROUNDS * clamp(clock / LEARN) ** 2.2;
	const low = Math.min(ROUNDS - 1, Math.floor(round));
	const photoMap = photos[low].map((p, i) => between(p, photos[low + 1][i], round - low));
	const textMap = texts[low].map((p, i) => between(p, texts[low + 1][i], round - low));

	const learned = clock >= LEARN;
	const joined = smooth((clock - LEARN - 0.5) / (JOIN - LEARN - 0.1));
	const turned = smooth((clock - TURN) / (DONE - TURN));
	const done = clock >= DONE;

	const rest = useMemo(() => axisAngle(compose(fit, undo(from))), [fit, from]);
	const pose = turned >= 1 ? fit : compose(about(rest.axis, rest.angle * turned), from);
	const best = useMemo(() => 1 - mismatch(photos[ROUNDS], texts[ROUNDS], fit), [photos, texts, fit]);
	const now = Math.max(0, 1 - mismatch(photoMap, textMap, pose));
	const scene = useMemo(() => sceneShare(texts[ROUNDS]), [texts]);
	const common = shared(photoMap, textMap);

	// --- the camera ----------------------------------------------------------
	const narrow = width < 640;
	const height = narrow ? 452 : Math.min(500, Math.max(400, width * 0.46));
	const near = narrow ? 53 : Math.min(height / 4.8, width / 10);
	const close = narrow ? Math.min(width / 4.4, 92) : height / 4.35;
	const scale = near + (close - near) * joined;
	const aside = (narrow ? { x: 0, y: height * 0.243 } : { x: Math.min(width * 0.235, 260), y: 0 });
	/** room for the two titles above the maps */
	const down = (narrow ? 7 : 12) * (1 - joined);
	const early = 1 - smooth((round - 3) / 9);
	const camera = compose(about([1, 0, 0], TILT), about([0, 1, 0], yaw));
	const look = (p: V3, side: -1 | 1) => {
		const far = Math.hypot(...p);
		const held = far > 1.8 ? 1 + early * ((1.8 + (far - 1.8) * 0.1) / far - 1) : 1;
		const [x, y, z] = turn(camera, p);
		return {
			x: width / 2 + side * aside.x * (1 - joined) + x * held * scale,
			y: height / 2 + down + side * aside.y * (1 - joined) - y * held * scale,
			front: clamp((z + 1.8) / 3.6),
		};
	};
	type Dot = ReturnType<typeof look>;

	const rings = Array.from({ length: SCENES }, (_, s) => look(middle(photoMap, s), -1));
	const dots = textMap.map((p) => look(turn(pose, p), 1));
	// good views bring all captions of a scene to one spot; with pieces, each way of writing keeps a layer of its own
	const layers: Dot[][] =
		pairs === "good"
			? [Array.from({ length: SCENES }, (_, s) => look(turn(pose, middle(textMap, s)), 1))]
			: Array.from({ length: STYLES }, (_, k) => Array.from({ length: SCENES }, (_, s) => dots[dotOf(s, k)]));
	const drawn = 0.12 + 0.88 * smooth((round - 1) / 9);

	// --- turning it by hand --------------------------------------------------
	const takeOver = () => {
		stop();
		const next = rng(seed * 101 + goes.current++);
		const axis: V3 = [next() - 0.5, next() - 0.5, next() - 0.5];
		setFrom(compose(about(axis, 1.5 + next() * 0.9), fit));
		setByHand(true);
		update({ clock: TURN, yaw });
	};
	/** where the pointer touches an unseen ball around the maps; past its edge, a drag rolls the ball */
	const grip = (e: React.PointerEvent): V3 => {
		const box = e.currentTarget.getBoundingClientRect();
		const ball = close * 1.9;
		const x = (e.clientX - box.left - width / 2) / ball;
		const y = -(e.clientY - box.top - height / 2) / ball;
		const r = Math.hypot(x, y);
		return r < 1 ? [x, y, Math.sqrt(1 - r * r)] : [x / r, y / r, 0];
	};
	const nudge = (spin: M3) => {
		const next = compose(compose(undo(camera), compose(spin, camera)), from);
		setFrom(next);
		// close enough: let it click into place
		if (1 - mismatch(photoMap, textMap, next) > best - 0.03) {
			drag.current = null;
			setByHand(false);
			start();
		}
	};
	const play = (reset: boolean) => {
		if (reset) {
			setFrom(STILL);
			setByHand(false);
			update({ clock: 0 });
		}
		start();
	};
	const choose = (next: Pairs) => {
		setPairs(next);
		play(true);
	};
	const stage = {
		onPointerDown: (e: React.PointerEvent) => {
			drag.current = { x: e.clientX, at: grip(e) };
			e.currentTarget.setPointerCapture(e.pointerId);
		},
		onPointerMove: (e: React.PointerEvent) => {
			if (!drag.current) return;
			const { x, at } = drag.current;
			const to = grip(e);
			drag.current = { x: e.clientX, at: to };
			if (!byHand) return update({ clock, yaw: yaw + (e.clientX - x) * 0.0095 });
			const axis: V3 = [at[1] * to[2] - at[2] * to[1], at[2] * to[0] - at[0] * to[2], at[0] * to[1] - at[1] * to[0]];
			const long = Math.hypot(...axis);
			if (long > 1e-6) nudge(about(axis, 1.6 * Math.asin(Math.min(1, long))));
		},
		onPointerUp: () => {
			drag.current = null;
		},
		onPointerCancel: () => {
			drag.current = null;
		},
		onKeyDown: (e: React.KeyboardEvent) => {
			const step = ({ ArrowLeft: [0, -1, 0], ArrowRight: [0, 1, 0], ArrowUp: [-1, 0, 0], ArrowDown: [1, 0, 0] } as Record<string, V3>)[e.key];
			if (!step) return;
			if (byHand) nudge(about(e.shiftKey && step[1] ? [0, 0, -step[1]] : step, 0.09));
			else if (step[1]) update({ clock, yaw: yaw + step[1] * 0.09 });
			else return;
			e.preventDefault();
		},
	};

	// the solid looks the same from 60 sides, so the shapes can overlap with every scene in the wrong place
	const fooled =
		byHand &&
		pairs === "good" &&
		now < 0.9 &&
		(() => {
			const flat = Array.from({ length: SCENES }, (_, s) => middle(photoMap, s));
			const moved = Array.from({ length: SCENES }, (_, s) => turn(pose, middle(textMap, s)));
			return flat.every((p) => Math.min(...moved.map((q) => Math.hypot(p[0] - q[0], p[1] - q[1], p[2] - q[2]))) < 0.32);
		})();

	const reading = byHand
		? fooled
			? "The shapes line up, but the scenes are in the wrong places. Go by the three names."
			: pairs === "good"
				? "Drag the text map until the three names meet. Pull past its edge to roll it. The other 17 scenes were never pointed out."
				: "Drag the text map to fit it as well as it will go. Two thirds is the most anyone can get out of it."
		: !learned
			? "Neither AI knows the other exists. Each starts from random dots, pulls the two halves of every pair together, and keeps its map spread out."
			: pairs === "good"
				? done
					? "One turn, and all 20 captions sit on their photos. The two AIs had learned the same map."
					: "Both have built the same shape. One is just turned a different way."
				: done
					? "This is the best turn there is. A third of the text map went to how people write, and what is left of the world is a flat shadow of it."
					: "The text AI has sorted its map by who is writing. Within each layer, the solid has been squashed flat.";

	const strokes = (layer: Dot[], color: string, wide: number, strength: number) =>
		LINKS.map(([a, b], i) => (
			<line
				key={i}
				x1={layer[a].x}
				y1={layer[a].y}
				x2={layer[b].x}
				y2={layer[b].y}
				stroke={color}
				strokeWidth={wide}
				strokeLinecap="round"
				opacity={drawn * strength * (0.25 + 0.75 * ((layer[a].front + layer[b].front) / 2))}
			/>
		));

	// a name goes to the first free place next to its dot
	const taken: { x: number; y: number; half: number }[] = [];
	const label = (at: Dot, name: string, color: string, above: boolean) => {
		const half = name.length * 3.9;
		const spots = [[0, above ? -15 : 25], [0, above ? 25 : -15], [half + 15, 5], [-half - 15, 5]].map(([dx, dy]) => ({
			x: Math.min(width - half - 2, Math.max(half + 2, at.x + dx)),
			y: at.y + dy,
			half,
		}));
		const spot = spots.find((p) => taken.every((q) => Math.abs(p.x - q.x) > p.half + q.half + 4 || Math.abs(p.y - q.y) > 18)) ?? spots[0];
		taken.push(spot);
		return (
			<text
				key={name + color}
				x={spot.x}
				y={spot.y}
				textAnchor="middle"
				fontSize="15"
				fontWeight="600"
				fill={color}
				stroke="var(--bg0)"
				strokeWidth="5"
				paintOrder="stroke"
			>
				{name}
			</text>
		);
	};

	return (
		<div className="p-2 sm:p-4">
			<div className="flex flex-wrap items-end gap-x-9 gap-y-4 mb-4">
				<fieldset className="min-w-0">
					<legend className="text-[15px] text-ink2 mb-2">The text AI learns from pairs made of</legend>
					<div className="flex flex-wrap gap-2">
						{(Object.keys(RECIPES) as Pairs[]).map((p) => (
							<Pill key={p} on={pairs === p} onClick={() => choose(p)}>
								{RECIPES[p].name}
							</Pill>
						))}
					</div>
				</fieldset>
				<div className="flex flex-wrap gap-2 lg:ml-auto">
					{byHand ? (
						<SchematicButton
							onClick={() => {
								setByHand(false);
								start();
							}}
							icon={RotateCw}
							active
						>
							Turn it for me
						</SchematicButton>
					) : (
						<SchematicButton onClick={() => (done ? play(true) : isRunning ? stop() : play(false))} icon={isRunning && !done ? Pause : Play} active={!done}>
							{done ? "Run again" : isRunning ? "Pause" : "Run"}
						</SchematicButton>
					)}
					{!byHand && (
						<SchematicButton onClick={takeOver} icon={Hand} active={done}>
							Turn it yourself
						</SchematicButton>
					)}
					<SchematicButton
						onClick={() => {
							setSeed((s) => s + 1);
							play(true);
						}}
						icon={Shuffle}
					>
						New start
					</SchematicButton>
				</div>
			</div>

			<div className="flex flex-wrap items-center gap-x-3 gap-y-2 text-[15px] leading-snug text-ink2 mb-5">
				<span className="px-3 py-1 rounded-md bg-bg2 text-ink">“{RECIPES[pairs].halves[0]}”</span>
				<span>goes with</span>
				<span className="px-3 py-1 rounded-md bg-bg2 text-ink">“{RECIPES[pairs].halves[1]}”</span>
				<span className="basis-full md:basis-0 md:grow md:min-w-[280px]">{RECIPES[pairs].does}</span>
			</div>

			<p className="text-[20px] leading-snug text-ink max-w-[46em] min-h-[110px] sm:min-h-[56px]" aria-live="polite">
				{reading}
			</p>

			<div
				ref={ref}
				tabIndex={0}
				role="application"
				aria-label="The two maps. Drag, or use the arrow keys, to turn them. Hold shift with left or right to roll."
				className={`relative select-none cursor-grab active:cursor-grabbing rounded-lg ${byHand ? "touch-none" : "touch-pan-y"}`}
				{...stage}
			>
				<svg width={width} height={height} className="block" role="img" aria-label={`${reading} Fit: ${percent(now)}.`}>
					{layers.map((layer, k) => (
						<g key={k}>
							{FACES.map((face, i) => (
								<polygon key={i} points={face.map((s) => `${layer[s].x.toFixed(1)},${layer[s].y.toFixed(1)}`).join(" ")} fill="var(--c)" opacity={drawn ** 3 * (pairs === "good" ? 0.075 : 0.03)} />
							))}
							{strokes(layer, "var(--c)", 2.5, 0.8)}
						</g>
					))}
					{strokes(rings, "var(--yellow)", 1.5, 0.75)}
					{joined > 0 &&
						dots.map((d, i) => {
							const ring = rings[Math.floor(i / STYLES)];
							if (Math.hypot(ring.x - d.x, ring.y - d.y) < 3) return null;
							return <line key={i} x1={ring.x} y1={ring.y} x2={d.x} y2={d.y} stroke="var(--red)" strokeWidth="1.4" strokeDasharray="4 4" opacity={joined * (pairs === "good" ? 0.5 : 0.6)} />;
						})}
					{dots.map((d, i) => (
						<circle key={i} cx={d.x} cy={d.y} r={(narrow ? 3 : 3.8) + d.front * 2} fill="var(--c)" opacity={0.45 + 0.55 * d.front} />
					))}
					{rings.map((d, i) => (
						<circle key={i} cx={d.x} cy={d.y} r={(narrow ? 5.5 : 7) + d.front * 2.5} fill="none" stroke="var(--yellow)" strokeWidth="2" opacity={0.4 + 0.6 * d.front} />
					))}
					{learned &&
						NAMED.map(({ scene: s, name }) => {
							const text = pairs === "good" ? layers[0][s] : layers[1][s];
							const met = joined > 0.5 && Math.hypot(text.x - rings[s].x, text.y - rings[s].y) < 14;
							// three layers leave no room for six names, so there a bold line leads from the photo to its caption
							const led = pairs === "bad" && joined > 0.5;
							return (
								<g key={s}>
									{led && !met && <line x1={rings[s].x} y1={rings[s].y} x2={text.x} y2={text.y} stroke="var(--red)" strokeWidth="3" strokeLinecap="round" />}
									<circle cx={rings[s].x} cy={rings[s].y} r={narrow ? 8 : 10} fill="none" stroke="var(--yellow)" strokeWidth="4" />
									<circle cx={text.x} cy={text.y} r={narrow ? 6 : 7.5} fill="var(--c)" stroke="var(--fg)" strokeWidth="2" />
									{label(rings[s], name, met ? "var(--fg)" : "var(--yellow)", true)}
									{!met && !led && label(text, name, "var(--c)", false)}
								</g>
							);
						})}
					{joined < 1 && (
						<g opacity={1 - joined} fontSize="17" fontWeight="600" stroke="var(--bg0)" strokeWidth="5" paintOrder="stroke">
							<text x={narrow ? 4 : width / 2 - aside.x} y={narrow ? 18 : 22} textAnchor={narrow ? "start" : "middle"} fill="var(--yellow)">
								Map of the image AI
							</text>
							<text x={narrow ? 4 : width / 2 + aside.x} y={narrow ? height / 2 + 16 : 22} textAnchor={narrow ? "start" : "middle"} fill="var(--c)">
								Map of the text AI
							</text>
						</g>
					)}
				</svg>
			</div>

			<div className="flex flex-wrap gap-x-5 gap-y-1 mt-1 mb-5">
				<Key color="var(--yellow)" ring>A photo</Key>
				<Key color="var(--c)" dot>A caption</Key>
				<Key color="var(--bg3)">Related scenes</Key>
				<Key color="var(--red)" dash>From a photo to its captions</Key>
			</div>

			<div className="grid gap-x-9 gap-y-6 sm:grid-cols-3">
				<Stat label="How well the maps fit, turned like this" value={joined > 0 ? percent(now) : "–"}>
					<div className="relative h-[9px] mt-2.5 rounded-full bg-bg2">
						<div className="absolute inset-y-0 left-0 rounded-full" style={{ width: percent(joined > 0 ? now : 0), background: "var(--c)" }} />
						{joined > 0 && <div className="absolute -inset-y-[4px] w-[2px] bg-ink" style={{ left: `calc(${percent(best)} - 2px)` }} />}
					</div>
					<p className="text-[14px] leading-snug text-ink4 mt-2">The upright mark is the best any turn can do.</p>
				</Stat>
				<Stat label="Of the text map, spent on the scene" value={learned ? percent(scene) : "–"}>
					<div className="flex h-[9px] mt-2.5 rounded-full bg-bg2 overflow-hidden">
						{learned && (
							<>
								<div style={{ width: percent(scene), background: "var(--c)" }} />
								<div className="flex-1" style={{ background: scene > 0.995 ? "var(--c)" : "var(--red)" }} />
							</>
						)}
					</div>
					<p className="text-[14px] leading-snug text-ink4 mt-2">{learned && scene < 0.995 ? `The other ${percent(1 - scene)} is about who wrote the caption.` : "Anything else is about who wrote the caption."}</p>
				</Stat>
				<Stat label="Closest scenes that both maps agree on" value={percent(common)}>
					<div className="relative h-[9px] mt-2.5 rounded-full bg-bg2">
						<div className="absolute inset-y-0 left-0 rounded-full" style={{ width: percent(common), background: "var(--c)" }} />
						<div className="absolute -inset-y-[4px] w-[2px] bg-ink2" style={{ left: "calc(15.8% - 1px)" }} />
					</div>
					<p className="text-[14px] leading-snug text-ink4 mt-2">Out of the three nearest to each scene. No turning needed. The mark is pure chance.</p>
				</Stat>
			</div>

			<p className="text-[15px] leading-snug text-ink2 mt-6 max-w-[62em]">
				This is a toy world of 20 scenes, each described in three ways of writing. Every scene is related to three others, in a pattern picked so that a finished map is a regular solid. Real maps have hundreds of dimensions and no tidy shape. The dots are really trained here, from random starts, by the method the proof in the paper covers. The image AI learns from pairs of photos of the same or a related scene in both settings.
			</p>
		</div>
	);
};

export default PlatonicMapsSimulation;
