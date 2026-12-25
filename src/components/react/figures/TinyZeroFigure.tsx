import React, { useCallback, useEffect, useRef, useState } from "react";
import { type Brain, type Board, DEFAULTS, EMPTY, after, choose, guess, holes, moves, newborn, result, search, selfPlay, winningLine } from "../simulations/TinyZero";
import { Figure, Key, Pill, useWidth } from "./parts";

interface Point {
	games: number;
	guess: number;
	look: number;
}
const measure = (brain: Brain): Point => ({ games: brain.games, guess: holes(brain, 0).ways, look: holes(brain, DEFAULTS.looks).ways });
const FIRST = measure(newborn(1));

const Mark: React.FC<{ kind: "X" | "O"; win: boolean }> = ({ kind, win }) => (
	<svg viewBox="0 0 40 40" className="absolute inset-0 w-full h-full" aria-hidden="true">
		{kind === "X" ? (
			<path d="M11,11L29,29M29,11L11,29" stroke={win ? "var(--c)" : "var(--fg)"} strokeWidth="4" strokeLinecap="round" />
		) : (
			<circle cx="20" cy="20" r="10" fill="none" stroke={win ? "var(--c)" : "var(--fg)"} strokeWidth="4" />
		)}
	</svg>
);

const Curve: React.FC<{ log: Point[]; ghost: Point[] | null; ghostName: string }> = ({ log, ghost, ghostName }) => {
	const [ref, width] = useWidth<HTMLDivElement>(400);
	const h = 216;
	const last = log[log.length - 1];
	const span = Math.max(200, last.games, ghost?.[ghost.length - 1].games ?? 0);
	const box = { l: 38, r: width - 10, t: 10, b: h - 40 };
	const sx = (g: number) => box.l + (g / span) * (box.r - box.l);
	const sy = (v: number) => box.b - (Math.min(v, 600) / 600) * (box.b - box.t);
	const line = (points: Point[], of: "guess" | "look") => points.map((p, i) => `${i ? "L" : "M"}${sx(p.games).toFixed(1)},${sy(p[of]).toFixed(1)}`).join("");
	return (
		<div ref={ref}>
			<svg width={width} height={h} className="block" role="img" aria-label={`Ways to beat it after ${last.games} games: ${last.guess} for the guess alone, ${last.look} with look-ahead.`}>
				{[0, 200, 400, 600].map((v) => (
					<g key={v}>
						<line x1={box.l} x2={box.r} y1={sy(v)} y2={sy(v)} stroke="var(--bg2)" />
						<text x={box.l - 8} y={sy(v) + 5} textAnchor="end" fontSize="14" fill="var(--fg2)">
							{v}
						</text>
					</g>
				))}
				{[0, span / 2, span].map((g) => (
					<text key={g} x={sx(g)} y={box.b + 19} textAnchor={g === span ? "end" : g ? "middle" : "start"} fontSize="14" fill="var(--fg2)">
						{g.toLocaleString("en")}
					</text>
				))}
				<text x={(box.l + box.r) / 2} y={h - 3} textAnchor="middle" fontSize="14" fill="var(--fg2)">
					Games against itself
				</text>
				{ghost && <path d={line(ghost, "guess")} fill="none" stroke="var(--fg4)" strokeWidth="2" strokeDasharray="4 4" />}
				<path d={line(log, "guess")} fill="none" stroke="var(--fg)" strokeWidth="2.5" strokeLinejoin="round" />
				<path d={line(log, "look")} fill="none" stroke="var(--c)" strokeWidth="2.5" strokeLinejoin="round" />
				<circle cx={sx(last.games)} cy={sy(last.guess)} r="5" fill="var(--fg)" stroke="var(--bg0h)" strokeWidth="2" />
				<circle cx={sx(last.games)} cy={sy(last.look)} r="5" fill="var(--c)" stroke="var(--bg0h)" strokeWidth="2" />
			</svg>
			{ghost && (
				<div className="mt-1">
					<Key color="var(--fg4)" dash>
						Guess alone, {ghostName}
					</Key>
				</div>
			)}
		</div>
	);
};

const TinyZeroFigure: React.FC = () => {
	const brain = useRef<Brain>(newborn(1));
	const seed = useRef(1);
	const frame = useRef(0);
	const [log, setLog] = useState<Point[]>([FIRST]);
	const [ghost, setGhost] = useState<Point[] | null>(null);
	const [odd, setOdd] = useState(true);
	const [training, setTraining] = useState(false);
	const [ahead, setAhead] = useState(false);
	const [played, setPlayed] = useState<number[]>([]);
	const [brainStarts, setBrainStarts] = useState(false);
	const [demo, setDemo] = useState<number[] | null>(null);

	const now = log[log.length - 1];
	const looks = ahead ? DEFAULTS.looks : 0;

	const board: Board = played.reduce((b, m) => after(b, m), EMPTY);
	const over = result(board);
	const brainsTurn = (played.length % 2 === 0) === brainStarts;
	const line = winningLine(board);
	// the odds it would give the player to move, whoever that is
	const odds = over !== null ? null : ahead ? search(brain.current, board, DEFAULTS.looks) : guess(brain.current, board).p;

	const clear = useCallback((starts: boolean) => {
		setDemo(null);
		setPlayed([]);
		setBrainStarts(starts);
	}, []);

	const train = useCallback(
		(games: number, withOdd: boolean) => {
			cancelAnimationFrame(frame.current);
			setTraining(true);
			clear(false);
			const goal = brain.current.games + games;
			const every = games > 200 ? 20 : 5;
			const settings = { ...DEFAULTS, noise: withOdd ? DEFAULTS.noise : 0 };
			const step = () => {
				for (let i = 0; i < every && brain.current.games < goal; i++) selfPlay(brain.current, settings);
				const point = measure(brain.current);
				setLog((l) => [...l, point]);
				if (brain.current.games < goal) frame.current = requestAnimationFrame(step);
				else setTraining(false);
			};
			frame.current = requestAnimationFrame(step);
		},
		[clear],
	);
	useEffect(() => () => cancelAnimationFrame(frame.current), []);

	const restart = (nextSeed: number) => {
		cancelAnimationFrame(frame.current);
		seed.current = nextSeed;
		brain.current = newborn(nextSeed);
		setTraining(false);
		setLog([FIRST]);
		clear(false);
	};
	const switchOdd = (to: boolean) => {
		if (to === odd) return;
		const trained = now.games;
		setGhost(trained ? log : null);
		setOdd(to);
		restart(seed.current);
		if (trained) train(trained, to);
	};

	// its reply, or the next move of a defeat being shown
	useEffect(() => {
		if (over !== null || training) return;
		if (!demo && !brainsTurn) return;
		const id = window.setTimeout(() => {
			const move = demo ? demo[played.length] : choose(brain.current, board, looks);
			setPlayed((p) => [...p, move]);
		}, demo ? 620 : 380);
		return () => clearTimeout(id);
	}, [played, brainsTurn, over, demo, training, looks]);

	const showDefeat = () => {
		const { example } = holes(brain.current, looks);
		if (!example) return;
		setBrainStarts(example.brainStarts);
		setPlayed([]);
		setDemo(example.moves);
	};

	const ways = ahead ? now.look : now.guess;
	const mine = brainStarts ? "O" : "X";
	let said = demo ? "Watch how it can be beaten." : brainsTurn ? "It is thinking." : `Your move. You are ${mine}.`;
	if (training) said = "Playing against itself.";
	else if (over === 0) said = "A draw. Perfect play on both sides always ends this way.";
	else if (over === -1) said = brainsTurn ? (demo ? "Beaten. It never learned what to do here." : "You won. You found a hole.") : "It won this one.";

	const button = "px-4 py-2 rounded-full border text-[15px] leading-tight font-semibold transition-colors disabled:opacity-40 disabled:cursor-default";
	const quiet = `${button} border-bg3 text-ink1 enabled:hover:border-[color:var(--c)] enabled:hover:text-ink`;

	return (
		<Figure
			title="Train a tiny AlphaGo Zero, then try to beat it"
			note="The same loop as AlphaGo Zero, on a game small enough to learn in seconds and to check completely. All of it runs in this page. The neural network is replaced by a table, because this game has only a few hundred different positions."
		>
			<div className="flex flex-wrap items-end gap-x-8 gap-y-4 mb-5">
				<div className="flex flex-wrap gap-2">
					<button type="button" disabled={training} onClick={() => train(100, odd)} className={`${button} bg-[var(--c)] border-[color:var(--c)] text-onhue`}>
						Play 100 games
					</button>
					<button type="button" disabled={training} onClick={() => train(1000, odd)} className={quiet}>
						Play 1,000
					</button>
					<button
						type="button"
						disabled={!now.games}
						onClick={() => {
							setGhost(null);
							restart(seed.current + 1);
						}}
						className={quiet}
					>
						Start over
					</button>
				</div>
				<fieldset className="min-w-0">
					<legend className="text-[15px] text-ink2 mb-2">When playing itself, it also tries odd moves</legend>
					<div className="flex gap-2">
						<Pill on={odd} onClick={() => switchOdd(true)}>
							Yes
						</Pill>
						<Pill on={!odd} onClick={() => switchOdd(false)}>
							No
						</Pill>
					</div>
				</fieldset>
			</div>

			<div className="grid sm:grid-cols-[minmax(0,300px)_minmax(0,1fr)] gap-x-9 gap-y-7">
				<div>
					<p className="text-[15px] text-ink2 mb-2">You play against</p>
					<div className="flex gap-2 mb-4">
						<Pill on={!ahead} onClick={() => { setAhead(false); clear(false); }}>
							Its guess
						</Pill>
						<Pill on={ahead} onClick={() => { setAhead(true); clear(false); }}>
							Guess and look ahead
						</Pill>
					</div>
					<div className="grid grid-cols-3 gap-[3px] bg-bg3 rounded-md overflow-hidden max-w-[300px]">
						{EMPTY.map((_, i) => {
							const turn = played.indexOf(i);
							const p = odds?.[i] ?? 0;
							const free = turn < 0;
							return (
								<button
									key={i}
									type="button"
									disabled={!free || brainsTurn || over !== null || training || demo !== null}
									onClick={() => setPlayed((l) => [...l, i])}
									aria-label={`Row ${Math.floor(i / 3) + 1}, column ${(i % 3) + 1}: ${free ? `open, it gives this move ${Math.round(p * 100)}%` : turn % 2 ? "O" : "X"}`}
									className="relative aspect-square bg-bg0h enabled:hover:bg-bg1 enabled:cursor-pointer focus-visible:outline-2 focus-visible:-outline-offset-4 focus-visible:outline-ink"
								>
									{!free && <Mark kind={turn % 2 ? "O" : "X"} win={Boolean(line?.includes(i))} />}
									{free && odds && moves(board).length > 0 && (
										<>
											<span
												className="absolute left-1/2 top-1/2 rounded-full bg-[var(--c)] opacity-45"
												style={{ width: `${Math.sqrt(p) * 82}%`, height: `${Math.sqrt(p) * 82}%`, transform: "translate(-50%,-50%)", transition: training ? "none" : "width .25s, height .25s" }}
											/>
											<span className="absolute inset-0 grid place-items-center text-[14px] font-semibold text-ink tabular-nums">{p >= 0.045 ? `${Math.round(p * 100)}%` : ""}</span>
										</>
									)}
								</button>
							);
						})}
					</div>
					<p className="text-[16px] leading-snug text-ink mt-3 min-h-[44px]" aria-live="polite">
						{said}
					</p>
					<div className="flex flex-wrap gap-2 mt-1">
						<button type="button" disabled={training} onClick={() => clear(false)} className={quiet}>
							New game
						</button>
						<button type="button" disabled={training} onClick={() => clear(true)} className={quiet}>
							It goes first
						</button>
					</div>
					<p className="text-[14px] leading-snug text-ink2 mt-3">The circles show where it thinks the next move should go.</p>
				</div>

				<div className="min-w-0">
					<p className="text-[17px] font-semibold text-ink">Ways to beat it, after {now.games.toLocaleString("en")} games</p>
					<div className="flex flex-wrap gap-x-8 gap-y-2 mt-2 mb-3">
						{(
							[
								["Its guess alone", now.guess, "var(--fg)"],
								["Guess and look ahead", now.look, "var(--c)"],
							] as const
						).map(([name, value, color]) => (
							<div key={name}>
								<p className="font-heading text-[46px] leading-none text-ink tabular-nums">{value}</p>
								<div className="mt-1.5">
									<Key color={color}>{name}</Key>
								</div>
							</div>
						))}
					</div>
					<Curve log={log} ghost={ghost} ghostName={odd ? "without odd moves" : "with odd moves"} />
					<div className="mt-3">
						<button type="button" disabled={training || !ways} onClick={showDefeat} className={quiet}>
							{ways ? `Show me one way to beat ${ahead ? "both together" : "its guess"}` : "No way left to beat it"}
						</button>
					</div>
				</div>
			</div>
		</Figure>
	);
};

export default TinyZeroFigure;
