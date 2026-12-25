import React, { useRef, useState } from "react";
import { slowZoneReport } from "../simulations/RendezvousSolver";
import { Figure, useWidth } from "./parts";

/**
 * What the solver is told at every point of "inside 18 m, stay under 15 cm per
 * minute", when the requirement is written as a minimum and as a switch. The
 * arrows are the downhill direction of the same function the simulation solves.
 */

const RADIUS = 18;
const LIMIT = 0.15;
const FAR = 30;
const FAST = 1;

const COLUMNS = [2, 5, 8, 11, 14, 17];
const ROWS = [0.3, 0.45, 0.6, 0.75, 0.9];

const Plane: React.FC<{
	title: string;
	code: string;
	useSwitch: boolean;
	ship: { range: number; speed: number };
	onMove: (range: number, speed: number) => void;
}> = ({ title, code, useSwitch, ship, onMove }) => {
	const [ref, width] = useWidth<HTMLDivElement>(340);
	const dragging = useRef(false);
	const h = 268;
	const box = { l: 38, r: width - 8, t: 10, b: h - 42 };
	const sx = (r: number) => box.l + (r / FAR) * (box.r - box.l);
	const sy = (s: number) => box.b - (s / FAST) * (box.b - box.t);
	const move = (e: React.PointerEvent<SVGSVGElement>) => {
		const r = e.currentTarget.getBoundingClientRect();
		const range = ((e.clientX - r.left - box.l) / (box.r - box.l)) * FAR;
		const speed = ((box.b - (e.clientY - r.top)) / (box.b - box.t)) * FAST;
		onMove(Math.min(FAR, Math.max(0, range)), Math.min(FAST, Math.max(0.02, speed)));
	};

	const arrow = (range: number, speed: number, big = false) => {
		const { value, term } = slowZoneReport(range, speed, RADIUS, LIMIT, useSwitch);
		if (term === "off" || value <= 0) return null;
		const [dx, dy] = term === "range" ? [1, 0] : [0, 1];
		const long = big ? 44 : 19;
		const [x, y] = [sx(range) + (big ? dx * 13 : -dx * long * 0.5), sy(speed) + (big ? dy * 13 : -dy * long * 0.5)];
		const [tx, ty] = [x + dx * long, y + dy * long];
		const head = big ? 9 : 5;
		return (
			<path
				d={`M${x},${y} L${tx},${ty} M${tx - dx * head - dy * head * 0.8},${ty - dy * head - dx * head * 0.8} L${tx},${ty} L${tx - dx * head + dy * head * 0.8},${ty - dy * head + dx * head * 0.8}`}
				fill="none"
				stroke={big ? "var(--c)" : "var(--fg2)"}
				strokeWidth={big ? 4 : 1.6}
				strokeLinecap="round"
				strokeLinejoin="round"
			/>
		);
	};

	/** small arrows make room for the spacecraft and for its own arrow */
	const clear = (range: number, speed: number) => {
		const [dx, dy] = [sx(range) - sx(ship.range), sy(speed) - sy(ship.speed)];
		const along = useSwitch ? dy : dx;
		const across = useSwitch ? dx : dy;
		return Math.abs(across) > 26 || along < -34 || along > 74;
	};

	const { value, term } = slowZoneReport(ship.range, ship.speed, RADIUS, LIMIT, useSwitch);
	const broken = ship.range <= RADIUS && ship.speed > LIMIT;
	const heard = !broken || term === "off" || value <= 0 ? "Nothing to fix" : term === "range" ? "Move away" : "Slow down";

	return (
		<div className="min-w-0 flex-1 basis-[270px]">
			<p className="text-[17px] leading-snug font-semibold text-ink">{title}</p>
			<p className="font-code text-[13px] leading-snug text-ink2 mb-2 whitespace-nowrap overflow-x-auto">{code}</p>
			<div ref={ref}>
				<svg
					width={width}
					height={h}
					className="block cursor-crosshair select-none"
					style={{ touchAction: "pan-y" }}
					onPointerDown={(e) => {
						dragging.current = true;
						e.currentTarget.setPointerCapture(e.pointerId);
						move(e);
					}}
					onPointerMove={(e) => dragging.current && move(e)}
					onPointerUp={() => (dragging.current = false)}
					onPointerCancel={() => (dragging.current = false)}
					role="img"
					aria-label={`${title}. The solver hears: ${heard}.`}
				>
					<rect x={sx(0)} y={box.t} width={sx(RADIUS) - sx(0)} height={sy(LIMIT) - box.t} fill="var(--red)" fillOpacity="0.2" />
					<line x1={box.l} x2={box.r} y1={box.b} y2={box.b} stroke="var(--bg3)" />
					<line x1={sx(0)} x2={sx(RADIUS)} y1={sy(LIMIT)} y2={sy(LIMIT)} stroke="var(--fg2)" strokeWidth="1.5" strokeDasharray="6 4" />
					<text x={box.r} y={sy(0.93)} textAnchor="end" fontSize="14" fill="var(--fg2)">
						Allowed
					</text>
					{[0, 0.5, 1].map((s) => (
						<text key={s} x={box.l - 7} y={sy(s) + 5} textAnchor="end" fontSize="14" fill="var(--fg2)">
							{s * 100}
						</text>
					))}
					{[0, 10, 18, 30].map((r) => (
						<text key={r} x={sx(r)} y={box.b + 18} textAnchor={r === 30 ? "end" : "middle"} fontSize="14" fill="var(--fg2)">
							{r}
						</text>
					))}
					<text x={(box.l + box.r) / 2} y={h - 4} textAnchor="middle" fontSize="14" fill="var(--fg2)">
						Metres from the target
					</text>
					{COLUMNS.map((r) => ROWS.map((s) => <g key={`${r}-${s}`}>{clear(r, s) && arrow(r, s)}</g>))}
					{broken && arrow(ship.range, ship.speed, true)}
					<circle cx={sx(ship.range)} cy={sy(ship.speed)} r="9" fill="var(--c)" stroke="var(--bg0h)" strokeWidth="3" />
				</svg>
			</div>
			<p className="text-[15px] text-ink2 mt-2">
				The solver hears{" "}
				<b className="block font-heading font-normal text-[32px] leading-none text-ink mt-1">{heard}</b>
			</p>
		</div>
	);
};

const LoopholeFigure: React.FC = () => {
	const [ship, setShip] = useState({ range: 7, speed: 0.67 });
	const onMove = (range: number, speed: number) => setShip({ range, speed });
	const inside = Math.max(0, RADIUS - ship.range);
	const times = ship.speed / LIMIT;
	return (
		<Figure
			title="The same speed limit, written two ways. Drag the spacecraft."
			note={
				<>
					Up is faster, in cm per minute. Red is forbidden: closer than 18 m and faster than 15.{" "}
					{ship.range <= RADIUS && times > 1
						? `This one is ${inside.toFixed(0)} m inside the zone at ${times.toFixed(1)} times the limit.`
						: "This one is allowed."}{" "}
					The arrows come from the solver in the simulation, which counts distance in hundreds of metres and speed in multiples of the limit.
				</>
			}
		>
			<div className="flex flex-wrap gap-x-6 gap-y-6">
				<Plane title="As a choice" code="minimum(R - range, speed - limit)" useSwitch={false} ship={ship} onMove={onMove} />
				<Plane title="As a switch" code="where(range <= R, speed - limit, off)" useSwitch ship={ship} onMove={onMove} />
			</div>
			<div className="grid sm:grid-cols-2 gap-x-6 gap-y-2 mt-4">
				<label className="block text-[15px] text-ink2">
					Distance <b className="text-ink font-semibold">{ship.range.toFixed(0)} m</b>
					<input type="range" min={0} max={FAR} step={1} value={ship.range} onChange={(e) => onMove(Number(e.target.value), ship.speed)} className="block w-full mt-1" style={{ accentColor: "var(--c)" }} />
				</label>
				<label className="block text-[15px] text-ink2">
					Speed <b className="text-ink font-semibold">{(ship.speed * 100).toFixed(0)} cm per minute</b>
					<input type="range" min={0.02} max={FAST} step={0.01} value={ship.speed} onChange={(e) => onMove(ship.range, Number(e.target.value))} className="block w-full mt-1" style={{ accentColor: "var(--c)" }} />
				</label>
			</div>
		</Figure>
	);
};

export default LoopholeFigure;
