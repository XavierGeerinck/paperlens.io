import React, { useState } from "react";
import katex from "katex";
import {
	ChevronDown,
	ChevronRight,
	HelpCircle,
	Calculator,
	BookOpen,
	Layers,
} from "lucide-react";

interface MathTerm {
	symbol: string;
	name: string;
	meaning: string;
}

interface WorkedExample {
	description: string;
	values: Record<string, string | number>;
	result: string;
}

interface ExpandableMathProps {
	equation: string;
	displayMode?: boolean;
	explanation: string;
	example?: WorkedExample;
	terms?: MathTerm[];
	defaultExpanded?: boolean;
}

function renderLatex(latex: string, displayMode: boolean = false): string {
	try {
		return katex.renderToString(latex, {
			throwOnError: false,
			displayMode,
		});
	} catch (e) {
		return `$${latex}$`;
	}
}

interface AccordionItemProps {
	icon: React.ReactNode;
	title: string;
	isOpen: boolean;
	onToggle: () => void;
	children: React.ReactNode;
}

function AccordionItem({
	icon,
	title,
	isOpen,
	onToggle,
	children,
}: AccordionItemProps) {
	return (
		<div className="border-t border-zinc-800 first:border-t-0">
			<button
				onClick={onToggle}
				className="w-full flex items-center gap-3 px-4 py-3 text-left hover:bg-zinc-800/50 transition-colors cursor-pointer"
			>
				<span className="text-[color:var(--c)]">{icon}</span>
				<span className="flex-1 text-[16px] font-semibold text-ink">
					{title}
				</span>
				<span className="text-zinc-500">
					{isOpen ? (
						<ChevronDown className="w-4 h-4" />
					) : (
						<ChevronRight className="w-4 h-4" />
					)}
				</span>
			</button>
			<div
				className={`overflow-hidden transition-all duration-300 ease-in-out ${
					isOpen ? "max-h-[500px] opacity-100" : "max-h-0 opacity-0"
				}`}
			>
				<div className="px-4 pb-4 pt-1">{children}</div>
			</div>
		</div>
	);
}

export default function ExpandableMath({
	equation,
	displayMode = true,
	explanation,
	example,
	terms,
	defaultExpanded = true,
}: ExpandableMathProps) {
	const [isExpanded, setIsExpanded] = useState(defaultExpanded);
	const [openSections, setOpenSections] = useState<Set<string>>(
		new Set(["explanation"]),
	);

	const toggleSection = (section: string) => {
		setOpenSections((prev) => {
			const newSet = new Set(prev);
			if (newSet.has(section)) {
				newSet.delete(section);
			} else {
				newSet.add(section);
			}
			return newSet;
		});
	};

	return (
		<div className="my-6 rounded-lg border border-bg2 bg-bg0h overflow-hidden">
			{/* Equation Header - Always Visible */}
			<div
				className="flex items-start gap-4 p-4 cursor-pointer hover:bg-zinc-800/30 transition-colors group"
				onClick={() => setIsExpanded(!isExpanded)}
			>
				<div className="flex-1">
					<div
						className="text-zinc-100 overflow-x-auto"
						dangerouslySetInnerHTML={{
							__html: renderLatex(equation, displayMode),
						}}
					/>
				</div>
				<button
					type="button"
					aria-expanded={isExpanded}
					aria-label="Explain this equation"
					className={`flex-shrink-0 p-1.5 rounded transition-all ${
						isExpanded
							? "bg-bg2 text-[color:var(--c)]"
							: "text-zinc-500 group-hover:text-[color:var(--c)]"
					}`}
				>
					<HelpCircle className="w-5 h-5" />
				</button>
			</div>

			{/* Expandable Content */}
			<div
				className={`transition-all duration-300 ease-in-out ${
					isExpanded ? "max-h-[1000px] opacity-100" : "max-h-0 opacity-0"
				}`}
			>
				<div className="border-t border-zinc-800 bg-transparent">
					{/* Plain English Explanation */}
					<AccordionItem
						icon={<BookOpen className="w-4 h-4" />}
						title="In plain English"
						isOpen={openSections.has("explanation")}
						onToggle={() => toggleSection("explanation")}
					>
						<p className="text-[17px] text-ink1 leading-relaxed">
							{explanation}
						</p>
					</AccordionItem>

					{/* Worked Example */}
					{example && (
						<AccordionItem
							icon={<Calculator className="w-4 h-4" />}
							title="Worked example"
							isOpen={openSections.has("example")}
							onToggle={() => toggleSection("example")}
						>
							<div className="space-y-3">
								<p className="text-[16px] text-ink2">
									{example.description}
								</p>
								<div className="flex flex-wrap gap-3">
									{Object.entries(example.values).map(([key, value]) => (
										<div
											key={key}
											className="flex items-center gap-2 px-3 py-1.5 bg-zinc-800/50 border border-zinc-700 rounded"
										>
											<span
												className="text-[color:var(--c)] text-sm"
												dangerouslySetInnerHTML={{
													__html: renderLatex(key, false),
												}}
											/>
											<span className="text-zinc-500">=</span>
											<span className="text-zinc-200 text-[16px]">
												{String(value)}
											</span>
										</div>
									))}
								</div>
								<div className="mt-3 p-3 bg-zinc-800/30 border border-zinc-700/50 rounded">
									<div className="text-[14px] font-semibold text-ink4 mb-2">
										Result
									</div>
									<div
										className="text-zinc-100"
										dangerouslySetInnerHTML={{
											__html: renderLatex(example.result, true),
										}}
									/>
								</div>
							</div>
						</AccordionItem>
					)}

					{/* Terms Breakdown */}
					{terms && terms.length > 0 && (
						<AccordionItem
							icon={<Layers className="w-4 h-4" />}
							title="What each symbol means"
							isOpen={openSections.has("terms")}
							onToggle={() => toggleSection("terms")}
						>
							<div className="space-y-3">
								{terms.map((term, idx) => (
									<div
										key={idx}
										className="flex items-start gap-4 p-3 bg-zinc-800/30 border border-zinc-700/50 rounded"
									>
										<div
											className="flex-shrink-0 min-w-[60px] text-center text-[color:var(--c)]"
											dangerouslySetInnerHTML={{
												__html: renderLatex(term.symbol, false),
											}}
										/>
										<div className="flex-1">
											<div className="text-[16px] font-semibold text-ink mb-1">
												{term.name}
											</div>
											<div className="text-[15px] text-ink2">
												{term.meaning}
											</div>
										</div>
									</div>
								))}
							</div>
						</AccordionItem>
					)}
				</div>
			</div>
		</div>
	);
}
