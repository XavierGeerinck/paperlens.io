import { createContext, useCallback, useContext, useEffect, useRef, useState } from "react";

export interface SimulationConfig<T> {
	initialState: T;
	tickRate?: number;
	onTick: (prevState: T, tick: number) => Partial<T>;
	onLog?: (state: T, tick: number) => string | null;
}

/**
 * Whether the simulation is on screen; DemoView provides it. A reader should
 * arrive at something already moving rather than at an empty panel with a Run
 * button, and nothing should keep ticking once it has been scrolled past.
 */
export const OnScreen = createContext(false);

export function useSimulation<T extends Record<string, unknown>>({
	initialState,
	tickRate = 200,
	onTick,
	onLog,
}: SimulationConfig<T>) {
	const onScreen = useContext(OnScreen);
	const started = useRef(false);
	const [isRunning, setIsRunning] = useState(false);
	const [state, setState] = useState<T>(initialState);
	const [logs, setLogs] = useState<string[]>([]);
	const [epoch, setEpoch] = useState(0);

	// Keep history for numeric values automatically
	const [history, setHistory] = useState<Record<string, number[]>>({});

	useEffect(() => {
		if (!onScreen || started.current) return;
		started.current = true;
		if (!matchMedia("(prefers-reduced-motion: reduce)").matches) setIsRunning(true);
	}, [onScreen]);

	useEffect(() => {
		let interval: number;
		if (isRunning && onScreen) {
			interval = window.setInterval(() => {
				setEpoch((e) => {
					const newEpoch = e + 1;

					setState((prev) => {
						const updates = onTick(prev, newEpoch);
						const newState = { ...prev, ...updates };

						// Update History for numbers
						setHistory((prevHist) => {
							const newHist = { ...prevHist };
							Object.keys(newState).forEach((key) => {
								const value = newState[key];
								if (typeof value === "number") {
									if (!newHist[key]) newHist[key] = [];
									const h = newHist[key];
									h.push(value);
									if (h.length > 50) h.shift();
								}
							});
							return newHist;
						});

						// Handle Logs
						if (onLog) {
							const logMsg = onLog(newState, newEpoch);
							if (logMsg) {
								setLogs((prevLogs) => [...prevLogs, logMsg].slice(-100)); // Keep last 100 logs
							}
						}

						return newState;
					});

					return newEpoch;
				});
			}, tickRate);
		}
		return () => clearInterval(interval);
	}, [isRunning, onScreen, onTick, onLog, tickRate]);

	const start = useCallback(() => {
		started.current = true;
		setIsRunning(true);
	}, []);
	const stop = useCallback(() => setIsRunning(false), []);
	const update = useCallback(
		(patch: Partial<T> | ((prevState: T) => Partial<T>)) => {
			setState((prev) => {
				const updates = typeof patch === "function" ? patch(prev) : patch;
				return { ...prev, ...updates };
			});
		},
		[],
	);
	const reset = useCallback(() => {
		setIsRunning(false);
		setState(initialState);
		setEpoch(0);
		setLogs([]);
		setHistory({});
	}, [initialState]);

	return { isRunning, state, logs, history, epoch, start, stop, reset, update };
}
