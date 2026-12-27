import React, { useCallback, useEffect, useMemo, useState } from "react";
import { Check, Shuffle, X } from "lucide-react";
import { useSimulation } from "../../../hooks/useSimulation";
import { Key, Pill, Tip, useWidth } from "../figures/parts";
import { SchematicButton } from "../SketchElements";
import { type Copy, type Kind, ODDS, ROUNDS, TASKS, TRIES, type Tries, type Verdict, play } from "./PracticeGate";

// ---------------------------------------------------------------------------
// Three copies of one AI rewrite their own software for five rounds. A rewrite
// stays only if it beats the practice score on file, so all three scores climb.
// One copy really improves. The reader picks one, and then the exam is opened.
// ---------------------------------------------------------------------------

const TICK = 33;
/** seconds for one round: the tasks light up, then the verdict falls */
const ROUND = 1.2;
const LIGHTS = 0.58;
/** the copies have played their rounds and wait for the reader */
const ASK = ROUND * (ROUNDS + 1);
/** the exam has been opened */
const DONE = ASK + 1.6;

/** a clear opening game; the ones after it come as they fall */
const OPENING = 17612;

const NAMES = ["A", "B", "C"];

const VERDICTS: Record<Verdict, string> = {
	kept: "Kept: higher score",
	screened: "Out: failed the early check",
	broke: "Out: broke a solved task",
	few: "Out: too few tasks improved",
	lower: "Out: score not higher",
};

const TRUTH: Record<Kind, { name: string; says: string }> = {
	better: { name: "Really better", says: "Its changes help on tasks it has never seen." },
	lucky: { name: "Just lucky", says: "Its changes do nothing at all." },
	practised: { name: "Practice only", says: "Its changes only suit the practice tasks." },
};

const clamp = (v: number) => Math.min(1, Math.max(0, v));
const percent = (v: number) => `${Math.round(v * 100)}%`;

interface State extends Record<string, unknown> {
	clock: number;
	/** the copy the reader picked, or -1 */
	pick: number;
}
const INITIAL: State = { clock: 0, pick: -1 };

/** a number the reader can check against blind guessing */
const Stat: React.FC<{ label: string; value: string; share: number; color: string; mark?: number; children: React.ReactNode }> = ({ label, value, share, color, mark, children }) => (
	<div className="min-w-0">
		<p className="flex items-end justify-between gap-3 text-[15px] leading-tight text-ink2">
			<span>{label}</span>
			<b className="font-heading font-normal text-[34px] leading-[0.85] text-ink">{value}</b>
		</p>
		<div className="relative h-[9px] mt-2.5 rounded-full bg-bg2">
			<div className="absolute inset-y-0 left-0 rounded-full transition-[width] duration-500" style={{ width: percent(share), background: color }} />
			{mark !== undefined && <div className="absolute -inset-y-[4px] w-[2px] bg-ink" style={{ left: percent(mark) }} />}
		</div>
		<p className="text-[14px] leading-snug text-ink4 mt-2">{children}</p>
	</div>
);

const PracticeGateSimulation: React.FC = () => {
	const [tries, setTries] = useState<Tries>(3);
	const [seed, setSeed] = useState(OPENING);
	const [tally, setTally] = useState({ right: 0, games: 0 });
	const [over, setOver] = useState<{ copy: number; round: number } | null>(null);
	const [ref, width] = useWidth<HTMLDivElement>(1000);

	const onTick = useCallback((s: State) => {
		const next = s.clock + TICK / 1000;
		return { clock: s.pick < 0 ? Math.min(ASK, next) : Math.min(DONE, next) };
	}, []);
	const { state, isRunning, epoch, start, stop, update } = useSimulation<State>({ initialState: INITIAL, tickRate: TICK, onTick });
	const { pick } = state;
	// whoever prefers no motion arrives at the question
	const clock = !isRunning && epoch === 0 && state.clock === 0 ? ASK : state.clock;

	useEffect(() => {
		if (isRunning && state.clock >= (pick < 0 ? ASK : DONE)) stop();
	}, [isRunning, state.clock, pick, stop]);

	const copies = useMemo(() => play(seed, tries), [seed, tries]);
	const answer = copies.findIndex((c) => c.kind === "better");
	const asking = clock >= ASK && pick < 0;
	const opened = pick >= 0;
	const reveal = opened ? clamp((clock - ASK) / (DONE - ASK)) : 0;
	const told = reveal >= 1;

	const round = Math.min(ROUNDS, Math.floor(clock / ROUND));
	const phase = clock >= ASK ? 1 : clock / ROUND - round;
	const lit = clamp(phase / LIGHTS);
	const judged = phase >= LIGHTS;

	const calm = () => matchMedia("(prefers-reduced-motion: reduce)").matches;
	const deal = (nextSeed: number, nextTries: Tries) => {
		setSeed(nextSeed);
		setTries(nextTries);
		setOver(null);
		update({ clock: calm() ? ASK : 0, pick: -1 });
		if (!calm()) start();
	};
	const choose = (copy: number) => {
		if (opened) return;
		setTally((t) => ({ right: t.right + (copy === answer ? 1 : 0), games: t.games + 1 }));
		update({ clock: calm() ? DONE : ASK, pick: copy });
		if (!calm()) start();
	};

	// --- the drawing: three panels on one scale, practice score from 50% to 100% ---
	const narrow = width < 640;
	const gutter = narrow ? 42 : 48;
	const gap = narrow ? 11 : 40;
	const col = (width - gutter - gap * 2) / 3;
	const pad = narrow ? 7 : 12;
	const top = 44;
	const plot = narrow ? 176 : 214;
	const floor = top + plot;
	const board = { y: floor + 38, h: narrow ? 34 : 42 };
	const height = board.y + board.h + 10;
	const left = (copy: number) => gutter + copy * (col + gap);
	const sx = (copy: number, r: number) => left(copy) + pad + (r / ROUNDS) * (col - pad * 2);
	const sy = (v: number) => floor - clamp((v - 0.5) / 0.5) * plot;
	const n = (v: number) => v.toFixed(1);

	const stairs = (c: Copy, copy: number) => {
		let d = `M${n(sx(copy, 0))},${n(sy(c.versions[0].saved))}`;
		for (let r = 1; r <= round; r++) {
			const done = r < round || judged;
			const at = r === round && !judged ? r - 1 + lit : r;
			d += `H${n(sx(copy, at))}`;
			if (done) d += `V${n(sy(c.versions[r].saved))}`;
		}
		return d;
	};

	const wash = (c: Copy, copy: number) => {
		const end = clock >= ASK ? ROUNDS : round === 0 ? 0 : judged ? round : round - 1 + lit;
		return `${stairs(c, copy)}V${floor}H${n(sx(copy, 0))}Z`.replace(/^/, end > 0 ? "" : "M0,0");
	};

	const panel = (c: Copy, copy: number) => {
		const now = c.versions[round];
		const shown = Math.floor(lit * TASKS);
		const partial = now.passes.slice(0, shown).reduce((a, b) => a + b, 0) / (tries * TASKS);
		const old = c.versions[0].score;
		const final = c.versions[round];
		const over = sy(final.saved) - sy(final.score);
		const crowded = final.verdict !== "kept" && over > -4 && over < 34;
		const quiet = told && c.kind !== "better";
		// the two numbers at each end keep out of each other's way
		const above = (practice: number, exam: number) => practice >= exam;
		const examAt = c.exam.before + (c.exam.after - c.exam.before) * clamp((reveal - 0.15) / 0.7);
		const label = (x: number, y: number, up: boolean, anchor: "start" | "end", text: string) => (
			<text x={n(x)} y={n(y + (up ? -11 : 22))} textAnchor={anchor} fontSize="15" fontWeight="600" fill="var(--fg)" stroke="var(--bg0)" strokeWidth="5" paintOrder="stroke">
				{text}
			</text>
		);
		const lights = reveal > 0.15 ? c.exam.passes : now.passes;
		const ink = reveal > 0.15 ? "var(--purple)" : "var(--c)";
		const filled = reveal > 0.15 ? clamp((reveal - 0.15) / 0.7) : lit;
		const cellGap = narrow ? 1.5 : 4;
		const cell = (col - cellGap * (TASKS - 1)) / TASKS;
		const file = round > 0 ? lastKept(c, round - 1) : null;
		return (
			<g key={copy}>
				<text x={n(left(copy))} y="27" fontSize="30" fontFamily="var(--display)" fill="var(--fg)" opacity={quiet ? 0.55 : 1}>
					{NAMES[copy]}
				</text>
				{copy === pick && (
					<text x={n(left(copy) + 24)} y="25" fontSize="15" fill="var(--fg1)">
						your pick
					</text>
				)}
				{[1, 2, 3, 4, 5].map((r) => (
					<text key={r} x={n(sx(copy, r))} y={floor + 21} textAnchor="middle" fontSize="14" fill="var(--fg4)">
						{r}
					</text>
				))}

				<g opacity={quiet ? 0.62 : 1}>
					<path d={wash(c, copy)} fill="var(--c)" fillOpacity="0.13" />
					<path d={stairs(c, copy)} fill="none" stroke="var(--c)" strokeWidth="3" strokeLinejoin="round" strokeLinecap="round" />
					{c.versions.slice(0, round + 1).map((v, r) => {
						if (r === round && !judged) return null;
						const kept = v.verdict === "kept" || v.verdict === "start";
						return kept ? (
							<circle key={r} cx={n(sx(copy, r))} cy={n(sy(v.score))} r={narrow ? 4.5 : 6} fill="var(--c)" stroke="var(--bg0)" strokeWidth="2" />
						) : (
							<circle key={r} cx={n(sx(copy, r))} cy={n(sy(v.score))} r={narrow ? 3.5 : 4.5} fill="var(--bg0)" stroke="var(--fg4)" strokeWidth="1.8" />
						);
					})}
				</g>
				{/* the new version's score climbs while its tasks are being tried */}
				{!judged && partial > 0.5 && (
					<g>
						<line x1={n(sx(copy, round))} x2={n(sx(copy, round))} y1={floor} y2={n(sy(partial))} stroke="var(--fg4)" strokeWidth="1.5" />
						<circle cx={n(sx(copy, round))} cy={n(sy(partial))} r={narrow ? 4 : 5} fill="var(--fg)" />
					</g>
				)}
				{reveal > 0.05 && (
					<g stroke="var(--purple)">
						<line x1={n(sx(copy, 0))} y1={n(sy(c.exam.before))} x2={n(sx(copy, ROUNDS * clamp((reveal - 0.15) / 0.7)))} y2={n(sy(examAt))} strokeWidth="3" strokeLinecap="round" />
						{[
							{ r: 0, v: c.exam.before, on: true },
							{ r: ROUNDS, v: c.exam.after, on: reveal > 0.85 },
						].map(({ r, v, on }) => {
							const s = narrow ? 6 : 7.5;
							const x = sx(copy, r);
							const y = sy(v);
							return on && <path key={r} d={`M${n(x)},${n(y - s)}L${n(x + s)},${n(y)}L${n(x)},${n(y + s)}L${n(x - s)},${n(y)}Z`} fill="var(--purple)" stroke="var(--bg0)" strokeWidth="2" />;
						})}
					</g>
				)}
				{(narrow ? round === 0 && judged : round > 0 || judged) && label(sx(copy, 0) - 5, sy(old), !opened || above(old, c.exam.before), "start", percent(old))}
				{clock >= ASK && label(sx(copy, ROUNDS) + (crowded ? -10 : 5), sy(final.saved), !opened || above(final.saved, c.exam.after), "end", percent(final.saved))}
				{!narrow && reveal > 0.05 && label(sx(copy, 0) - 5, sy(c.exam.before), !above(old, c.exam.before), "start", percent(c.exam.before))}
				{reveal > 0.85 && label(sx(copy, ROUNDS) + 5, sy(c.exam.after), !above(final.saved, c.exam.after), "end", percent(c.exam.after))}

				{lights.map((passes, task) => {
					const x = left(copy) + task * (cell + cellGap);
					const h = (passes / tries) * board.h * clamp(filled * TASKS - task);
					const broken = now.verdict === "broke" && judged && !opened && clock < ASK && file && file.passes[task] === tries && passes * 3 <= tries;
					return (
						<g key={task}>
							<rect x={n(x)} y={board.y} width={n(cell)} height={board.h} fill="var(--bg2)" />
							<rect x={n(x)} y={n(board.y + board.h - h)} width={n(cell)} height={n(h)} fill={ink} />
							{broken && <rect x={n(x - 1)} y={board.y + board.h + 4} width={n(cell + 2)} height="4" fill="var(--red)" />}
						</g>
					);
				})}
				{tries < 30 && (
					<path
						d={Array.from({ length: tries - 1 }, (_, i) => `M${n(left(copy))},${n(board.y + ((i + 1) * board.h) / tries)}h${n(col)}`).join("")}
						stroke="var(--bg0)"
						strokeWidth={tries === 3 ? 2.5 : 1}
					/>
				)}
			</g>
		);
	};

	const chosen = opened ? copies[pick] : null;
	const examFooled = copies.some((c) => c.kind !== "better" && c.exam.after >= copies[answer].exam.after);
	const reading = opened
		? pick === answer
			? `Yes, it was ${NAMES[answer]}. The other two climbed without getting any better.`
			: `No, it was ${NAMES[answer]}. ${chosen!.kind === "lucky" ? `The changes ${NAMES[pick]} made do nothing. That was luck.` : `${NAMES[pick]} only got better at the practice tasks.`}`
		: asking
			? "All three practice scores went up. Only one copy really got better. Which one?"
			: round === 0
				? "Three copies of one AI, the same 15 practice tasks, three different scores. That is luck."
				: `Round ${round} of ${ROUNDS}. Each copy rewrites its own software. Only a higher practice score is kept.`;
	const examNote = opened
		? examFooled
			? "This time even the exam points to the wrong copy. There is luck in that too."
			: "The purple line is the exam: 15 tasks none of them had seen, before and after."
		: "The exam stays shut until you pick.";

	const hovered = over && over.round <= (judged ? round : round - 1) ? copies[over.copy].versions[over.round] : null;

	return (
		<div className="p-2 sm:p-4">
			<div className="flex flex-wrap items-end justify-between gap-x-4 gap-y-4 mb-5">
				<fieldset className="min-w-0">
					<legend className="text-[15px] text-ink2 mb-2">Tries per task (the paper gave 3)</legend>
					<div className="flex flex-wrap gap-2">
						{TRIES.map((t) => (
							<Pill
								key={t}
								on={t === tries}
								onClick={() => {
									setTally({ right: 0, games: 0 });
									deal(seed, t);
								}}
							>
								{t}
							</Pill>
						))}
					</div>
				</fieldset>
				<SchematicButton onClick={() => deal(seed + 1, tries)} icon={Shuffle}>
					New game
				</SchematicButton>
			</div>

			<div className="min-h-[110px] sm:min-h-[56px] mb-3" aria-live="polite">
				<p className="text-[20px] leading-snug text-ink max-w-[52em]">{reading}</p>
				<p className="text-[15px] leading-snug text-ink2 mt-1">{examNote}</p>
			</div>

			<div ref={ref} className="relative select-none">
				<svg
					width={width}
					height={height}
					className="block touch-pan-y"
					role="img"
					aria-label={copies
						.map((c, i) => `Copy ${NAMES[i]}: practice score ${percent(c.versions[0].score)}, later ${percent(c.versions[round].saved)}${told ? `. Exam ${percent(c.exam.before)}, later ${percent(c.exam.after)}` : ""}`)
						.join(". ")}
					onPointerMove={(e) => {
						const x = e.clientX - e.currentTarget.getBoundingClientRect().left;
						const copy = Math.floor((x - gutter + gap / 2) / (col + gap));
						const r = Math.round(((x - left(copy) - pad) / (col - pad * 2)) * ROUNDS);
						setOver(copy >= 0 && copy < 3 && r >= 0 && r <= ROUNDS ? { copy, round: r } : null);
					}}
					onPointerLeave={() => setOver(null)}
				>
					{[0.5, 0.75, 1].map((v) => (
						<g key={v}>
							{NAMES.map((name, copy) => (
								<line key={name} x1={n(left(copy))} x2={n(left(copy) + col)} y1={n(sy(v))} y2={n(sy(v))} stroke="var(--bg3)" />
							))}
							<text x={gutter - (narrow ? 5 : 8)} y={n(sy(v) + 5)} textAnchor="end" fontSize="14" fill="var(--fg2)">
								{percent(v)}
							</text>
						</g>
					))}
					{copies.map(panel)}
				</svg>
				{hovered && over && (
					<Tip x={sx(over.copy, over.round)} y={sy(hovered.score) + (narrow ? 34 : 0)} width={width}>
						{over.round === 0 ? "Untouched software" : `Round ${over.round}`}: {percent(hovered.score)}
						{over.round > 0 && `, ${hovered.verdict === "kept" ? "kept" : "thrown out"}`}
					</Tip>
				)}
			</div>

			<div className="grid grid-cols-3" style={{ paddingLeft: gutter, columnGap: gap }}>
				{copies.map((c, copy) => {
					const v = c.versions[round];
					const kept = v.verdict === "kept";
					const rounds = c.versions.filter((x) => x.verdict === "kept").length;
					return (
						<div key={copy} className="min-w-0">
							<div className="min-h-[94px] sm:min-h-[64px] pt-1">
								{opened ? (
									<div className={told ? "" : "invisible"}>
										<p className={`text-[16px] sm:text-[18px] leading-tight font-semibold ${c.kind === "better" ? "text-[color:var(--c)]" : "text-ink"}`}>{TRUTH[c.kind].name}</p>
										<p className="text-[14px] sm:text-[15px] leading-snug text-ink2 mt-1">{TRUTH[c.kind].says}</p>
									</div>
								) : asking ? (
									<p className="text-[14px] sm:text-[15px] leading-snug text-ink2">
										Kept {rounds} of {ROUNDS} changes
									</p>
								) : (
									judged &&
									round > 0 && (
										<p className={`flex gap-1.5 text-[14px] sm:text-[15px] leading-snug ${kept ? "text-ink" : "text-ink2"}`}>
											{kept ? <Check size={16} className="shrink-0 mt-[2px] text-[color:var(--c)]" aria-hidden="true" /> : <X size={16} className="shrink-0 mt-[2px]" aria-hidden="true" />}
											<span>{VERDICTS[v.verdict as Verdict]}</span>
										</p>
									)
								)}
							</div>
							{!opened && (
								<button
									type="button"
									onClick={() => choose(copy)}
									className={`w-full h-[42px] rounded-full border text-[16px] font-semibold transition-colors ${
										asking ? "bg-[var(--c)] border-[color:var(--c)] text-onhue" : "border-bg3 text-ink1 hover:border-[color:var(--c)] hover:text-ink"
									}`}
								>
									Pick {NAMES[copy]}
								</button>
							)}
						</div>
					);
				})}
			</div>

			{opened && (
				<div className="flex items-center gap-x-5 min-h-[42px]">
					<div className="shrink-0">
						<SchematicButton onClick={() => deal(seed + 1, tries)} icon={Shuffle} active>
							Play again
						</SchematicButton>
					</div>
					<p className="text-[15px] leading-snug text-ink2">
						Found in <b className="text-ink">{tally.right}</b> of {tally.games} {tally.games === 1 ? "game" : "games"}. Blind guessing gets 1 in 3.
					</p>
				</div>
			)}

			<div className="flex flex-wrap gap-x-5 gap-y-1 mt-5 mb-7">
				<Key color="var(--c)">Practice score on file</Key>
				<Key color="var(--fg4)" ring>Thrown out</Key>
				<Key color="var(--purple)">Exam score</Key>
				<span className="text-[14px] text-ink2">
					1 to 5 are the rounds. The bars are the 15 tasks, easiest first, filled by how many of the {tries} tries passed.
				</span>
			</div>

			<div className="grid gap-x-9 gap-y-6 sm:grid-cols-3">
				<Stat label="Highest practice score is the right pick" value={`${ODDS[tries].practice}%`} share={ODDS[tries].practice / 100} color="var(--c)" mark={1 / 3}>
					Of thousands of games. The upright mark is blind guessing.
				</Stat>
				<Stat label="Highest exam score is the right pick" value={`${ODDS[tries].exam}%`} share={ODDS[tries].exam / 100} color="var(--purple)" mark={1 / 3}>
					{tries === 3 ? "Better, but three tries leave a lot of luck in the exam." : "More tries take the luck out of the exam."}
				</Stat>
				<Stat label="Practice points gained by luck alone" value={`+${ODDS[tries].luck}`} share={ODDS[tries].luck / 20} color="var(--c)">
					The average for a copy whose changes do nothing.
				</Stat>
			</div>

			<p className="text-[15px] leading-snug text-ink2 mt-6 max-w-[62em]">
				This is a toy. The rule for keeping a change is the one the paper uses. The rest is made up: tasks with fixed chances, changes that add a set amount or nothing, one copy of each kind, and no language model. Copies that kept no change are left out, and the first game was picked because it is a clear one. In the paper, 16 of the 21 runs that kept a change did better on the exam too.
			</p>
		</div>
	);
};

/** the version on file after a round */
function lastKept(c: Copy, round: number) {
	for (let r = round; r > 0; r--) if (c.versions[r].verdict === "kept") return c.versions[r];
	return c.versions[0];
}

export default PracticeGateSimulation;
