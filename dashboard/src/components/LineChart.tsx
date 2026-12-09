import { useMemo, useRef, useState } from "react";

export interface Series { name: string; color: string; points: { x: number; y: number }[] }

interface Props {
  series: Series[];
  xLabel: string;
  yLabel: string;
  logX?: boolean;
  formatX?: (x: number) => string;
  formatY?: (y: number) => string;
  height?: number;
}

const W = 640;
const M = { top: 30, right: 96, bottom: 36, left: 52 };

function niceTicks(max: number, count = 4): number[] {
  if (max <= 0) return [0];
  const raw = max / count;
  const mag = 10 ** Math.floor(Math.log10(raw));
  const step = [1, 2, 2.5, 5, 10].map((m) => m * mag).find((s) => s >= raw) ?? raw;
  const ticks = [];
  for (let v = 0; v <= max + 1e-9; v += step) ticks.push(v);
  return ticks;
}

/** Multi-series line chart: 2px lines, crosshair + one tooltip for every series, legend, direct end labels,
 *  and a table view (the relief path for sub-3:1 series colors). */
export function LineChart({ series, xLabel, yLabel, logX, formatX = String, formatY = (y) => y.toFixed(1),
  height = 280 }: Props) {
  const [hoverX, setHoverX] = useState<number | null>(null);
  const [table, setTable] = useState(false);
  const ref = useRef<SVGSVGElement>(null);
  const H = height;
  const xs = useMemo(() => Array.from(new Set(series.flatMap((s) => s.points.map((p) => p.x)))).sort((a, b) => a - b),
    [series]);
  const yMax = Math.max(1e-9, ...series.flatMap((s) => s.points.map((p) => p.y)));
  const yTicks = niceTicks(yMax);
  const yTop = yTicks[yTicks.length - 1] || yMax;
  const tx = (x: number) => (logX ? Math.log2(x) : x);
  const xMin = tx(xs[0] ?? 1);
  const xMax = tx(xs[xs.length - 1] ?? 2);
  const sx = (x: number) => M.left + ((tx(x) - xMin) / Math.max(1e-9, xMax - xMin)) * (W - M.left - M.right);
  const sy = (y: number) => H - M.bottom - (y / yTop) * (H - M.top - M.bottom);
  // Log axes tick at data positions (powers of two); linear axes get nice round ticks inside the data range.
  const xTickVals = logX
    ? xs.filter((_, i) => i % Math.max(1, Math.ceil(xs.length / 7)) === 0)
    : niceTicks(xs[xs.length - 1] ?? 1, 5).filter((t) => t >= (xs[0] ?? 0) && t <= (xs[xs.length - 1] ?? 0));

  function onMove(e: React.PointerEvent<SVGSVGElement>) {
    const svg = ref.current;
    if (!svg || xs.length === 0) return;
    const rect = svg.getBoundingClientRect();
    const px = ((e.clientX - rect.left) / rect.width) * W;
    let best = xs[0];
    for (const x of xs) if (Math.abs(sx(x) - px) < Math.abs(sx(best) - px)) best = x;
    setHoverX(best);
  }

  if (series.every((s) => s.points.length === 0)) return <div className="empty">No data for this view.</div>;

  return (
    <div className="chart">
      <button className="toggle" onClick={() => setTable(!table)} aria-pressed={table}>
        {table ? "Chart" : "Table"}
      </button>
      {series.length > 1 && (
        <div className="legend" aria-label="legend">
          {series.map((s) => (
            <span key={s.name}><span className="swatch" style={{ background: s.color }} />{s.name}</span>
          ))}
        </div>
      )}
      {table ? (
        <table>
          <thead><tr><th>{xLabel}</th>{series.map((s) => <th key={s.name} className="num">{s.name}</th>)}</tr></thead>
          <tbody>
            {xs.map((x) => (
              <tr key={x}><td>{formatX(x)}</td>
                {series.map((s) => {
                  const p = s.points.find((q) => q.x === x);
                  return <td key={s.name} className="num">{p ? formatY(p.y) : "-"}</td>;
                })}
              </tr>
            ))}
          </tbody>
        </table>
      ) : (
        <>
          <svg ref={ref} viewBox={`0 0 ${W} ${H}`} role="img" aria-label={`${yLabel} by ${xLabel}`}
            onPointerMove={onMove} onPointerLeave={() => setHoverX(null)} tabIndex={0}
            onKeyDown={(e) => {
              if (!xs.length) return;
              const i = hoverX === null ? 0 : xs.indexOf(hoverX);
              if (e.key === "ArrowRight") setHoverX(xs[Math.min(xs.length - 1, i + 1)]);
              if (e.key === "ArrowLeft") setHoverX(xs[Math.max(0, i - 1)]);
            }}>
            {yTicks.map((t) => (
              <g key={t}>
                <line x1={M.left} x2={W - M.right} y1={sy(t)} y2={sy(t)} stroke="var(--grid)" strokeWidth={1} />
                <text x={M.left - 6} y={sy(t) + 4} textAnchor="end">{formatY(t)}</text>
              </g>
            ))}
            <line x1={M.left} x2={W - M.right} y1={sy(0)} y2={sy(0)} stroke="var(--axis)" />
            {xTickVals.map((x) => (
              <text key={x} x={sx(x)} y={H - M.bottom + 16} textAnchor="middle">{formatX(x)}</text>
            ))}
            <text x={(W - M.right + M.left) / 2} y={H - 4} textAnchor="middle">{xLabel}</text>
            <text x={M.left - 6} y={12} textAnchor="start">{yLabel}</text>
            {series.map((s) => (
              <g key={s.name}>
                <path d={s.points.map((p, i) => `${i ? "L" : "M"}${sx(p.x)},${sy(p.y)}`).join("")}
                  fill="none" stroke={s.color} strokeWidth={2} strokeLinejoin="round" />
                {s.points.length > 0 && (
                  <text className="direct" x={sx(s.points[s.points.length - 1].x) + 6}
                    y={sy(s.points[s.points.length - 1].y) + 4}>{s.name}</text>
                )}
              </g>
            ))}
            {hoverX !== null && (
              <g>
                <line x1={sx(hoverX)} x2={sx(hoverX)} y1={M.top} y2={sy(0)} stroke="var(--axis)" strokeWidth={1} />
                {series.map((s) => {
                  const p = s.points.find((q) => q.x === hoverX);
                  return p ? <circle key={s.name} cx={sx(p.x)} cy={sy(p.y)} r={4} fill={s.color}
                    stroke="var(--surface-1)" strokeWidth={2} /> : null;
                })}
              </g>
            )}
          </svg>
          {hoverX !== null && (
            <div className="tooltip" style={{ left: `${(sx(hoverX) / W) * 100}%`, top: 8,
              transform: sx(hoverX) > W * 0.6 ? "translateX(calc(-100% - 12px))" : "translateX(12px)" }}>
              <div><span className="name">{xLabel}: </span>{formatX(hoverX)}</div>
              {series.map((s) => {
                const p = s.points.find((q) => q.x === hoverX);
                return (
                  <div className="row" key={s.name}>
                    <span className="key" style={{ background: s.color }} />
                    <strong>{p ? formatY(p.y) : "-"}</strong><span className="name">{s.name}</span>
                  </div>
                );
              })}
            </div>
          )}
        </>
      )}
    </div>
  );
}
