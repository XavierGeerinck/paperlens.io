import { type FC, type LazyExoticComponent, lazy, Suspense, useEffect, useState } from "react";
import { OnScreen } from "../../hooks/useSimulation";

interface DemoViewProps {
	simulationName?: string;
}

/**
 * Every file in ./simulations is picked up by name. Each is its own chunk: a
 * page carries one simulation, so it should not download forty.
 */
const modules = import.meta.glob<FC>("./simulations/*.tsx", { import: "default" });

const REGISTRY: Record<string, LazyExoticComponent<FC>> = {};

for (const [path, load] of Object.entries(modules)) {
	// ./simulations/MySim.tsx -> MySim
	const name = path.split("/").pop()!.replace(/\.tsx$/, "");
	const Component = lazy(async () => ({ default: await load() }));
	REGISTRY[name] = Component;
	// "BrainMimetic" finds BrainMimeticSimulation, which older entries rely on
	REGISTRY[name.replace(/Simulation$/, "")] ??= Component;
}

const DemoView: FC<DemoViewProps> = ({ simulationName }) => {
	const [onScreen, setOnScreen] = useState(false);

	useEffect(() => {
		// the island itself is empty until the simulation has loaded, so its panel is watched instead
		const panel = document.getElementById("simulation");
		if (!panel) return setOnScreen(true);
		const observer = new IntersectionObserver((e) => setOnScreen(e[e.length - 1].isIntersecting), {
			rootMargin: "-20% 0px",
		});
		observer.observe(panel);
		return () => observer.disconnect();
	}, []);

	const Component = simulationName ? REGISTRY[simulationName] : null;

	if (!Component) {
		return (
			<div className="p-6 text-[16px] text-ink1">
				<p>
					The simulation <b className="text-ink">{simulationName ?? "(none)"}</b> is not in the registry.
				</p>
				<p className="mt-2 text-ink4">
					Add src/components/react/simulations/{simulationName ?? "Name"}.tsx and it loads here on its own. The
					article is unaffected.
				</p>
			</div>
		);
	}

	// an empty fallback keeps the island `:empty`, which is what holds its space open
	return (
		<OnScreen.Provider value={onScreen}>
			<Suspense fallback={null}>
				<Component />
			</Suspense>
		</OnScreen.Provider>
	);
};

export default DemoView;
