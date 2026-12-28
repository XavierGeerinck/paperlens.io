export const CANVAS_WIDTH = 800;
export const CANVAS_HEIGHT = 400;
export const GRID_RES = 20;
export const AGENT_RADIUS = 12;
export const GOAL_RADIUS = 20;

export interface Point {
	x: number;
	y: number;
}
export interface Obstacle extends Point {
	id: string;
	radius: number;
}
export const distance = (p1: Point, p2: Point) => Math.hypot(p1.x - p2.x, p1.y - p2.y);

// Cost surface for the control simulation.
export const createCostMap = (goal: Point, obstacles: Obstacle[]) => {
	const map: number[][] = [];
	const rows = Math.ceil(CANVAS_HEIGHT / GRID_RES);
	const cols = Math.ceil(CANVAS_WIDTH / GRID_RES);

	for (let r = 0; r < rows; r++) {
		const row = [];
		for (let c = 0; c < cols; c++) {
			const x = c * GRID_RES + GRID_RES / 2;
			const y = r * GRID_RES + GRID_RES / 2;
			const point = { x, y };

			let val = distance(point, goal);
			// Penalize obstacles heavily
			for (const obs of obstacles) {
				if (distance(point, obs) < obs.radius + AGENT_RADIUS + 5) {
					val += 1000;
				}
			}
			row.push(val);
		}
		map.push(row);
	}
	return map;
};
