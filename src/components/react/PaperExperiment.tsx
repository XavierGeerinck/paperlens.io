import { useId, useMemo } from "react";
import { Pause, Play, RotateCcw } from "lucide-react";
import { useSimulation } from "../../hooks/useSimulation";
import { SchematicButton, SchematicCard } from "./SketchElements";

export interface Experiment {
  title: string;
  input: string;
  range: [min: number, max: number, step: number];
  start: number;
  metric: string;
  /** A change happens at the next recorded event, with no intermediate values. */
  stepped?: boolean;
  series: [string, string];
  caption: string;
  tips: [string, string];
  /** Intermediate results also drive the article's executable walkthrough. */
  run: (x: number) => {
    inputs: Record<string, number | string | number[]>;
    intermediate: Record<string, number | string | number[]>;
    values: [number, number];
  };
}

const format = new Intl.NumberFormat("en", { maximumFractionDigits: 3 }).format;
const palette = ["var(--fg2)", "var(--c)"];

/**
 * Compare two calculations over a shared input range. Both use the same vertical
 * scale. The highlighted point and readouts always reflect the slider's value.
 * @param props.model The article's numerical example, labels and reading guide.
 * @returns A chart with a keyboard-accessible slider and manual playback.
 * @example <PaperExperiment model={experiment} />
 */
export default function PaperExperiment({ model }: { model: Experiment }) {
  const id = useId();
  const [min, max, step] = model.range;
  const count = Math.round((max - min) / step);
  const samples = useMemo(() => Array.from({ length: count + 1 }, (_, i) => {
    const x = Number((min + step * i).toFixed(6));
    return { x, values: model.run(x).values };
  }), [model, min, step, count]);
  const { state, isRunning, start, stop, update, reset } = useSimulation({
    initialState: { index: Math.round((model.start - min) / step), direction: 1 },
    tickRate: Math.max(100, Math.min(1200, 6200 / count)),
    onTick: ({ index, direction }) => {
      const next = index === count ? -1 : index === 0 ? 1 : direction;
      return { index: index + next, direction: next };
    },
  });
  const point = samples[state.index];
  const values = samples.flatMap((p) => p.values);
  const bottom = Math.min(0, ...values);
  const top = Math.max(0, ...values);
  const horizontal = (i: number) => 4 + 392 * i / count;
  const vertical = (y: number) => 146 - 138 * (y - bottom) / (top - bottom || 1);
  const ticks = [top, (top + bottom) / 2, bottom];
  const line = (series: number) => samples.map((p, i) => {
    const x = horizontal(i);
    const y = vertical(p.values[series]);
    if (model.stepped && i > 0) return `${x},${vertical(samples[i - 1].values[series])} ${x},${y}`;
    return `${x},${y}`;
  }).join(" ");

  return (
    <SchematicCard title={model.title} status="Worked example">
      <div className="grid items-center gap-6 lg:grid-cols-[3fr_2fr]">
        <figure className="min-w-0">
          <div className="grid grid-cols-2 gap-3">
            {model.series.map((label, i) => (
              <div key={label} style={{ color: palette[i] }}>
                <div className="text-[15px] leading-tight">
                  <span className="mr-2 inline-block w-6 align-middle border-t-2" style={{ borderColor: palette[i], borderStyle: i ? "solid" : "dashed" }} />
                  {label}
                </div>
                <strong className="text-[28px] tabular-nums">{format(point.values[i])}</strong>
              </div>
            ))}
          </div>
          <div className="mt-3 text-[14px] text-ink2">{model.metric}</div>
          <div className="grid grid-cols-[auto_1fr] items-stretch gap-x-2">
            <div className="flex flex-col justify-between py-0.5 text-right text-[13px] leading-none text-ink2">
              {ticks.map((tick) => <span key={tick}>{format(tick)}</span>)}
            </div>
            <div className="min-w-0">
              <svg className="block h-[160px] w-full" viewBox="0 0 400 154" preserveAspectRatio="none" role="img"
                aria-label={`${model.metric} by ${model.input}. ${model.caption}`}>
                {ticks.map((tick) => <line key={tick} x1="4" x2="396" y1={vertical(tick)} y2={vertical(tick)} stroke="var(--bg3)" />)}
                <line x1={horizontal(state.index)} x2={horizontal(state.index)} y1="8" y2="146" stroke="var(--fg4)" />
                {model.series.map((label, k) => (
                  <g key={label} stroke={palette[k]}>
                    <polyline fill="none" strokeWidth="2.5" strokeDasharray={k ? undefined : "6 4"}
                      vectorEffect="non-scaling-stroke" strokeLinejoin="round"
                      points={line(k)} />
                    <rect x={horizontal(state.index) - 3} y={vertical(point.values[k]) - 3} width="6" height="6" fill={palette[k]} />
                  </g>
                ))}
              </svg>
            </div>
            <div className="col-start-2 flex justify-between gap-2 text-center text-[13px] text-ink2">
              <span>{format(min)}</span><span>{model.input}</span><span>{format(max)}</span>
            </div>
          </div>
          <figcaption className="mt-3 text-[15px] leading-snug text-ink1">{model.caption}</figcaption>
        </figure>
        <div>
          <label htmlFor={id} className="flex justify-between gap-3 text-[16px] font-semibold text-ink">
            {model.input}<output className="text-[color:var(--c)]">{format(point.x)}</output>
          </label>
          <input id={id} type="range" min={min} max={max} step={step} value={point.x}
            className="my-3 w-full" onChange={(event) => {
              stop();
              update({ index: Math.round((event.currentTarget.valueAsNumber - min) / step) });
            }} />
          <div className="flex flex-wrap gap-2">
            <SchematicButton active onClick={isRunning ? stop : start} icon={isRunning ? Pause : Play}>
              {isRunning ? "Pause" : "Play"}
            </SchematicButton>
            <SchematicButton onClick={reset} icon={RotateCcw}>Reset</SchematicButton>
          </div>
          <h3 className="mb-1 mt-5 text-[16px] font-semibold text-ink">What to try</h3>
          <ul className="list-disc space-y-1 pl-5 text-[15px] leading-snug text-ink2">
            {model.tips.map((tip) => <li key={tip}>{tip}</li>)}
          </ul>
        </div>
      </div>
    </SchematicCard>
  );
}
