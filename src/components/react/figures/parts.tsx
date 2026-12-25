import React, { useCallback, useEffect, useRef, useState } from "react";

/**
 * What the drawn figures share: they are laid out in real pixels, so type stays
 * readable on a phone instead of shrinking with the drawing.
 */
export function useWidth<T extends HTMLElement>(fallback = 600) {
	const [width, setWidth] = useState(fallback);
	const observer = useRef<ResizeObserver | null>(null);
	const ref = useCallback((node: T | null) => {
		observer.current?.disconnect();
		if (!node) return;
		setWidth(node.clientWidth || fallback);
		observer.current = new ResizeObserver((e) => setWidth(Math.round(e[0].contentRect.width) || fallback));
		observer.current.observe(node);
	}, []);
	useEffect(() => () => observer.current?.disconnect(), []);
	return [ref, width] as const;
}

/** a drawn figure inside the text */
export const Figure: React.FC<{ title: string; note?: React.ReactNode; children: React.ReactNode }> = ({
	title,
	note,
	children,
}) => (
	<figure
		className="m-0 rounded-lg border border-bg2 bg-bg0h px-4 py-4 sm:px-6 sm:py-5 [&_svg]:max-w-full"
		style={{ fontFamily: "var(--ui)", fontVariantNumeric: "tabular-nums" }}
	>
		<figcaption className="text-[18px] leading-snug font-semibold text-ink mb-3">{title}</figcaption>
		{children}
		{note && <p className="text-[15px] leading-snug text-ink2 mt-3">{note}</p>}
	</figure>
);

export const Pill: React.FC<{
	on: boolean;
	onClick: () => void;
	children: React.ReactNode;
}> = ({ on, onClick, children }) => (
	<button
		type="button"
		aria-pressed={on}
		onClick={onClick}
		className={`px-4 py-2 rounded-full border text-[15px] leading-tight font-semibold transition-colors ${
			on
				? "bg-[var(--c)] border-[color:var(--c)] text-onhue"
				: "bg-transparent border-bg3 text-ink1 hover:border-[color:var(--c)] hover:text-ink"
		}`}
	>
		{children}
	</button>
);

/** a colour, or a dash pattern, and the name it stands for */
export const Key: React.FC<{ color: string; dash?: boolean; dot?: boolean; ring?: boolean; children: React.ReactNode }> = ({
	color,
	dash,
	dot,
	ring,
	children,
}) => (
	<span className="inline-flex items-center gap-2 text-[14px] text-ink2">
		<svg width="20" height="10" aria-hidden="true">
			{ring ? (
				<circle cx="10" cy="5" r="3.7" fill="none" stroke={color} strokeWidth="2" />
			) : dot ? (
				<circle cx="10" cy="5" r="4.5" fill={color} />
			) : (
				<line x1="0" x2="20" y1="5" y2="5" stroke={color} strokeWidth="2.5" strokeDasharray={dash ? "5 4" : undefined} />
			)}
		</svg>
		{children}
	</span>
);

/** text beside the pointer, kept inside the drawing */
export const Tip: React.FC<{ x: number; y: number; width: number; children: React.ReactNode }> = ({
	x,
	y,
	width,
	children,
}) => (
	<div
		className="absolute z-10 pointer-events-none rounded-md bg-ink text-onhue px-2.5 py-1.5 text-[14px] leading-snug font-semibold whitespace-nowrap"
		style={{
			left: x,
			top: y,
			transform: `translate(${x > width * 0.6 ? "calc(-100% - 12px)" : "12px"}, -50%)`,
		}}
	>
		{children}
	</div>
);
