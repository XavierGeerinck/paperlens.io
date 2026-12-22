import React from "react";

/**
 * Shared chrome for the simulations.
 *
 * A panel is a plain-language heading and room around it; it has no frame, because
 * it already sits on the black panel the page lays down for it. The accent is the
 * entry's paper colour (`--c`), so a simulation on yellow paper has yellow
 * buttons without knowing about it. The rest of the palette comes from
 * tailwind.config.mjs and src/styles/global.css.
 */

const KEEP_CAPS =
	/^(AI|SAE|SEAL|LLM|MOE|KV|KV-CACHE|VVPA|JEPA|CSP|EUV|LACE|ASML|GPU|CPU|HBM4|RL|MPC|TTT-E2E|OBS|UART|MMIO|SFT|MLA|MODEL1|KONA-1|EP|F2R|V2|TTT|DNA|7B)$/;
const NAMES: Record<string, string> = {
	MOE: "MoE",
	SOPHON: "Sophon",
	"SOPHON-REALTIME": "Sophon-Realtime",
	LEWM: "LeWM",
	LACE: "Lace",
	"KONA-1": "Kona-1",
	RECURLOOP: "Recurloop",
	MINTZERO: "MintZero",
	LOOPMAX: "LoopMax",
	FERMATA: "Fermata",
	EFFICIENTJEV: "EfficientJev",
	ECHOWM: "EchoWM",
	DIRECTACT: "DirectAct",
	AUTHORITYKV: "AuthorityKV",
	ALPHAGENOME: "AlphaGenome",
	ALETHEIA: "Aletheia",
	ENGRAM: "Engram",
	"DELTA-SOFTMAX": "Delta-Softmax",
	"GPU-TIME": "GPU time",
};

/**
 * The simulations were titled like instrument panels ("MOE_ARCHITECTURE_COMPARISON",
 * "FERMATA // WAITING TOY"). This sets them as a sentence and leaves alone
 * anything already written as one.
 */
export function plainTitle(title: string): string {
	const text = title
		.replace(/_/g, " ")
		.replace(/\s*\/\/\s*/g, ": ")
		.replace(/\s+TOY$/, "")
		.replace(/\s+/g, " ")
		.trim();
	let start = true;
	return text
		.split(" ")
		.map((word) => {
			const [, open, core, close] = word.match(/^([^A-Za-z0-9]*)(.*?)([^A-Za-z0-9]*)$/)!;
			const shouting = core.length > 1 && core === core.toUpperCase() && /[A-Z]/.test(core);
			let out = core;
			if (NAMES[core]) out = NAMES[core];
			else if (shouting && !KEEP_CAPS.test(core)) out = core.toLowerCase();
			if (start && /[a-z]/.test(out[0] ?? "") && shouting) out = out[0].toUpperCase() + out.slice(1);
			if (core) start = false;
			return open + out + close;
		})
		.join(" ");
}

export const LabCard: React.FC<{
	children: React.ReactNode;
	title?: string;
	status?: string;
	className?: string;
}> = ({ children, title, status, className = "" }) => (
	<div className={`relative border border-transparent rounded-lg ${className}`}>
		{(title || status) && (
			<div className="flex flex-wrap items-baseline justify-between gap-x-4 gap-y-0.5 px-4 pt-3">
				{title && (
					<span className="text-[17px] leading-tight font-semibold text-ink">{plainTitle(title)}</span>
				)}
				{status && <span className="text-[13px] text-ink4">{plainTitle(status)}</span>}
			</div>
		)}

		<div className="p-4">{children}</div>
	</div>
);

export const TechBadge: React.FC<{ label: string; color?: string }> = ({
	label,
	color = "text-[color:var(--c)]",
}) => (
	<span className={`inline-flex items-center text-[13px] font-semibold ${color}`}>{plainTitle(label)}</span>
);

export const DataReadout: React.FC<{
	label: string;
	value: string | React.ReactNode;
}> = ({ label, value }) => (
	<div className="flex flex-col">
		<span className="text-[13px] text-ink4 mb-0.5">{plainTitle(label)}</span>
		<span className="text-[15px] sm:text-[16px] text-ink1 tabular-nums truncate">{value}</span>
	</div>
);

// --- Aliases kept so existing simulations keep working ---

export const SketchCircle: React.FC<{
	children: React.ReactNode;
	className?: string;
	color?: string;
}> = ({ children, className = "" }) => (
	<div className={`relative inline-block ${className}`}>{children}</div>
);

export const SketchBox = LabCard;
export const SchematicCard = LabCard;

export const SchematicButton = ({
	onClick,
	children,
	icon: Icon,
	label,
	active,
	disabled,
}: any) => {
	const iconElement = React.isValidElement(Icon) ? (
		Icon
	) : Icon ? (
		<Icon size={14} />
	) : null;

	return (
		<button
			type="button"
			onClick={onClick}
			disabled={disabled}
			className={`px-4 py-2 rounded-full border text-[15px] leading-tight font-semibold transition-colors flex items-center gap-2 disabled:opacity-40 disabled:cursor-not-allowed ${
				active
					? "bg-[var(--c)] border-[color:var(--c)] text-onhue"
					: "bg-transparent border-bg3 text-ink1 hover:border-[color:var(--c)] hover:text-ink"
			}`}
		>
			{iconElement}
			{typeof children === "string" ? plainTitle(children) : children || (typeof label === "string" ? plainTitle(label) : label)}
		</button>
	);
};

export const DataLabel = DataReadout;

// --- SVGs ---

export const SketchArrowRight: React.FC<{
	className?: string;
	color?: string;
}> = ({ className = "", color = "currentColor" }) => (
	<svg
		className={`overflow-visible ${className}`}
		width="40"
		height="12"
		viewBox="0 0 40 12"
		aria-hidden="true"
	>
		<path
			d="M0,6 L38,6 M34,2 L39,6 L34,10"
			fill="none"
			stroke={color}
			strokeWidth="1.5"
		/>
	</svg>
);

export const SketchUnderline: React.FC<{
	className?: string;
	color?: string;
}> = ({ className = "" }) => (
	<div className={`h-px w-full bg-bg3 ${className}`} />
);

export const SketchHighlight: React.FC<{
	className?: string;
	color?: string;
}> = ({ className = "" }) => (
	<div className={`absolute inset-0 bg-bg1 ${className}`} />
);

export const SketchFilters = () => null;
