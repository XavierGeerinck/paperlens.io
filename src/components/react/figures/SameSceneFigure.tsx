import React, { useMemo, useState } from "react";
import { FACES, LINKS, type V3, about, bestTurn, compose, dotOf, learn, mismatch, pairLoss, turn } from "../simulations/PlatonicWorld";
import { Figure, Key, Pill, useWidth } from "./parts";

/**
 * The objection of arXiv:2611.16182, on the toy world of the main simulation:
 * when a pair only ever shows one and the same scene, every spread-out map gets
 * a perfect score, so two AIs have no reason to agree.
 *
 * AVERAGE holds the fit at the best turn (mirror images allowed) over 100 pairs
 * of random starts; scripts/platonic.test.ts recomputes it.
 */
export const AVERAGE: { linked: number; after40: number; after400: number }[] = [
	{ linked: 0, after40: 0.333, after400: 0.333 },
	{ linked: 0.01, after40: 0.356, after400: 0.733 },
	{ linked: 0.02, after40: 0.41, after400: 0.933 },
	{ linked: 0.05, after40: 0.566, after400: 1 },
	{ linked: 0.1, after40: 0.746, after400: 1 },
	{ linked: 0.15, after40: 0.876, after400: 1 },
	{ linked: 0.2, after40: 0.951, after400: 1 },
	{ linked: 0.3, after40: 0.996, after400: 1 },
	{ linked: 0.4, after40: 1, after400: 1 },
];
const SEED = 11;
const percent = (v: number) => `${Math.round(v * 100)}%`;

const SameSceneFigure: React.FC = () => {
	const [step, setStep] = useState(0);
	const [rounds, setRounds] = useState<40 | 400>(400);
	const [yaw, setYaw] = useState(0.5);
	const [drag, setDrag] = useState<number | null>(null);
	const [mapRef, mapWidth] = useWidth<HTMLDivElement>(340);
	const [plotRef, plotWidth] = useWidth<HTMLDivElement>(380);
	const { linked } = AVERAGE[step];

	const { a, b, loss, fit } = useMemo(() => {
		const a = learn(SEED * 2 + 1, "good", rounds, linked)[rounds];
		const raw = learn(SEED * 2 + 2, "good", rounds, linked)[rounds];
		const by = bestTurn(a, raw, true);
		return { a, b: raw.map((p) => turn(by, p)), loss: pairLoss(raw, "good", linked), fit: 1 - mismatch(a, raw, by) };
	}, [linked, rounds]);

	// --- the two maps, laid over each other as well as they go ----------------
	const mapH = Math.min(300, mapWidth * 0.86);
	const scale = mapH / 4.5;
	const camera = compose(about([1, 0, 0], 0.36), about([0, 1, 0], yaw));
	const look = (p: V3) => {
		const far = Math.hypot(...p);
		const held = far > 2.15 ? (2.15 + (far - 2.15) * 0.25) / far : 1;
		const [x, y, z] = turn(camera, p);
		// rounded, so that the server and the browser write the same numbers
		const tidy = (v: number) => Math.round(v * 100) / 100;
		return { x: tidy(mapWidth / 2 + x * held * scale), y: tidy(mapH / 2 - y * held * scale), front: tidy(Math.min(1, Math.max(0, (z + 1.8) / 3.6))) };
	};
	const one = Array.from({ length: 20 }, (_, s) => look(a[dotOf(s, 0)]));
	const two = Array.from({ length: 20 }, (_, s) => look(b[dotOf(s, 0)]));

	// --- the average over many starts ----------------------------------------
	const plotH = 300;
	const box = { l: 46, r: plotWidth - 16, t: 30, b: plotH - 46 };
	const sx = (v: number) => Math.round((box.l + (v / 0.4) * (box.r - box.l)) * 10) / 10;
	const sy = (v: number) => Math.round((box.b - v * (box.b - box.t)) * 10) / 10;
	const path = (key: "after40" | "after400") => AVERAGE.map((p, i) => `${i ? "L" : "M"}${sx(p.linked).toFixed(1)},${sy(p[key]).toFixed(1)}`).join("");
	const key = rounds === 40 ? "after40" : "after400";
	// the value sits below its dot, except where the 40-round line runs under it
	const beside = rounds === 40 && step > 3 && AVERAGE[step].after40 < 0.99;
	const atEdge = step === AVERAGE.length - 1;

	const says =
		step === 0
			? "Every pair shows one scene twice. The training score is perfect, for both AIs, and their maps have nothing to do with each other. More training changes nothing."
			: fit > 0.99
				? `Now ${percent(linked)} of pairs join two related scenes. The training score is worse, and the maps are the same.`
				: `With ${percent(linked)} of pairs joining two related scenes, the maps are being pulled towards the same shape, but ${rounds} rounds ${rounds === 40 ? "are" : "were"} not enough to finish.`;

	return (
		<Figure
			title="A perfect training score, and two maps that do not match"
			note="The toy world from the top of the page, with whole captions for the text AI and whole photos for the image AI. The left side shows one pair of AIs, turned to their best fit. The right side averages 100 pairs. Two unrelated maps reach about 33% by luck."
		>
			<div className="flex flex-wrap items-end gap-x-9 gap-y-4 mb-4">
				<label className="block text-[15px] text-ink2 basis-[260px] flex-1 max-w-[400px]">
					Pairs that join two different, related scenes: <b className="text-ink font-semibold">{percent(linked)}</b>
					<input type="range" min={0} max={AVERAGE.length - 1} step={1} value={step} aria-valuetext={percent(linked)} onChange={(e) => setStep(Number(e.target.value))} className="block w-full mt-3 mb-1.5 accent-[color:var(--c)]" />
					<span className="flex justify-between text-[14px] text-ink4">
						<span>Only the same scene</span>
						<span>40%</span>
					</span>
				</label>
				<fieldset className="min-w-0">
					<legend className="text-[15px] text-ink2 mb-2">Rounds of training</legend>
					<div className="flex gap-2">
						<Pill on={rounds === 40} onClick={() => setRounds(40)}>
							40
						</Pill>
						<Pill on={rounds === 400} onClick={() => setRounds(400)}>
							400
						</Pill>
					</div>
				</fieldset>
			</div>
			<p className="text-[17px] leading-snug text-ink min-h-[96px] sm:min-h-[48px]" aria-live="polite">
				{says}
			</p>
			<div className="flex flex-wrap gap-x-9 gap-y-1 mt-3 text-[15px] text-ink2">
				<span>
					Distance between the halves of a pair, 0 is perfect: <b className="text-ink font-semibold">{loss.toFixed(2)}</b>
				</span>
				<span>
					Fit of these two maps: <b className="text-ink font-semibold">{percent(fit)}</b>
				</span>
			</div>
			<div className="grid gap-x-8 gap-y-6 sm:grid-cols-2 mt-3">
				<div ref={mapRef} className="min-w-0">
					<svg
						width={mapWidth}
						height={mapH}
						className="block touch-pan-y cursor-grab active:cursor-grabbing"
						role="img"
						aria-label={`Two maps laid over each other. Fit: ${percent(fit)}.`}
						onPointerDown={(e) => {
							e.currentTarget.setPointerCapture(e.pointerId);
							setDrag(e.clientX);
						}}
						onPointerMove={(e) => {
							if (drag === null) return;
							setYaw((y) => y + (e.clientX - drag) * 0.011);
							setDrag(e.clientX);
						}}
						onPointerUp={() => setDrag(null)}
						onPointerCancel={() => setDrag(null)}
					>
						{fit > 0.9 && FACES.map((f, i) => <polygon key={i} points={f.map((s) => `${two[s].x},${two[s].y}`).join(" ")} fill="var(--c)" opacity="0.07" />)}
						{[
							{ map: two, color: "var(--c)", wide: 2.2 },
							{ map: one, color: "var(--yellow)", wide: 1.3 },
						].map(({ map, color, wide }) =>
							LINKS.map(([p, q]) => (
								<line key={`${color}${p}-${q}`} x1={map[p].x} y1={map[p].y} x2={map[q].x} y2={map[q].y} stroke={color} strokeWidth={wide} opacity={0.2 + 0.45 * ((map[p].front + map[q].front) / 2)} />
							)),
						)}
						{one.map((p, i) => (
							<line key={i} x1={p.x} y1={p.y} x2={two[i].x} y2={two[i].y} stroke="var(--red)" strokeWidth="1.6" strokeDasharray="4 4" opacity="0.8" />
						))}
						{two.map((p, i) => (
							<circle key={i} cx={p.x} cy={p.y} r={3.4 + p.front * 2} fill="var(--c)" />
						))}
						{one.map((p, i) => (
							<circle key={i} cx={p.x} cy={p.y} r={5.5 + p.front * 2} fill="none" stroke="var(--yellow)" strokeWidth="2" />
						))}
					</svg>
					<div className="flex flex-wrap gap-x-4 gap-y-1 mt-2">
						<Key color="var(--yellow)" ring>Image AI</Key>
						<Key color="var(--c)" dot>Text AI</Key>
						<Key color="var(--red)" dash>Same scene</Key>
					</div>
				</div>
				<div ref={plotRef} className="min-w-0">
					<svg width={plotWidth} height={plotH} className="block" role="img" aria-label={AVERAGE.map((p) => `${percent(p.linked)} linked: ${percent(p.after40)} after 40 rounds, ${percent(p.after400)} after 400`).join(". ")}>
						{[0, 0.5, 1].map((v) => (
							<g key={v}>
								<line x1={box.l} x2={box.r} y1={sy(v)} y2={sy(v)} stroke="var(--bg2)" />
								<text x={box.l - 8} y={sy(v) + 5} textAnchor="end" fontSize="14" fill="var(--fg2)">
									{percent(v)}
								</text>
							</g>
						))}
						{[0, 0.1, 0.2, 0.3, 0.4].map((v) => (
							<text key={v} x={sx(v)} y={box.b + 20} textAnchor="middle" fontSize="14" fill="var(--fg2)">
								{percent(v)}
							</text>
						))}
						<text x={(box.l + box.r) / 2} y={plotH - 4} textAnchor="middle" fontSize="14" fill="var(--fg2)">
							Pairs that join two related scenes
						</text>
						<path d={path("after40")} fill="none" stroke="var(--c)" strokeWidth={rounds === 40 ? 3 : 2} opacity={rounds === 40 ? 1 : 0.45} strokeDasharray="6 4" />
						<path d={path("after400")} fill="none" stroke="var(--c)" strokeWidth={rounds === 400 ? 3 : 2} opacity={rounds === 400 ? 1 : 0.45} />
						<text x={sx(0.2)} y={sy(1) - 10} textAnchor="middle" fontSize="14" fill="var(--fg1)">
							400 rounds
						</text>
						<text x={sx(0.105)} y={sy(0.7) + 14} fontSize="14" fill="var(--fg1)" stroke="var(--bg0h)" strokeWidth="4" paintOrder="stroke">
							40 rounds
						</text>
						<circle cx={sx(linked)} cy={sy(AVERAGE[step][key])} r="7.5" fill="var(--c)" stroke="var(--bg0h)" strokeWidth="2.5" />
						<text x={sx(linked) + (beside ? -13 : 13)} y={sy(AVERAGE[step][key]) + (beside ? 6 : 24)} textAnchor={beside || atEdge ? "end" : "start"} fontSize="15" fontWeight="600" fill="var(--fg)" stroke="var(--bg0h)" strokeWidth="5" paintOrder="stroke">
							{percent(AVERAGE[step][key])}
						</text>
					</svg>
					<p className="text-[14px] leading-snug text-ink2 mt-2">How well two maps fit at the best turn, on average</p>
				</div>
			</div>
		</Figure>
	);
};

export default SameSceneFigure;
