import { useState } from "react";

interface Props {
  data: { label: string; value: number; note?: string }[];
  max?: number;
  unit: string;
  color?: string;
}

const W = 400;
const H = 220;
const M = { top: 16, right: 8, bottom: 28, left: 40 };

/** Single-series vertical bars: 4px rounded data ends anchored to the baseline, 2px surface gap,
 *  per-bar hover/focus tooltip, selective labels (min and max only), table view. */
export function BarChart({ data, max = 100, unit, color = "var(--series-1)" }: Props) {
  const [hover, setHover] = useState<number | null>(null);
  const [table, setTable] = useState(false);
  if (!data.length) return <div className="empty">No telemetry for this scenario.</div>;
  const plotW = W - M.left - M.right;
  const slot = plotW / data.length;
  const bw = Math.max(4, slot - 2 - slot * 0.35);
  const sy = (v: number) => H - M.bottom - (Math.min(v, max) / max) * (H - M.top - M.bottom);
  const vals = data.map((d) => d.value);
  const minI = vals.indexOf(Math.min(...vals));
  const maxI = vals.indexOf(Math.max(...vals));
  const ticks = [0, max / 2, max];
  return (
    <div className="chart">
      <button className="toggle" onClick={() => setTable(!table)}>{table ? "Chart" : "Table"}</button>
      {table ? (
        <table><thead><tr><th>GPU</th><th className="num">{unit}</th><th>Note</th></tr></thead>
          <tbody>{data.map((d) => <tr key={d.label}><td>{d.label}</td><td className="num">{d.value.toFixed(1)}</td>
            <td>{d.note ?? ""}</td></tr>)}</tbody></table>
      ) : (
        <>
          <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label={`per-GPU ${unit}`}>
            {ticks.map((t) => (
              <g key={t}>
                <line x1={M.left} x2={W - M.right} y1={sy(t)} y2={sy(t)} stroke="var(--grid)" />
                <text x={M.left - 6} y={sy(t) + 4} textAnchor="end">{t}</text>
              </g>
            ))}
            {data.map((d, i) => {
              const x = M.left + i * slot + (slot - bw) / 2;
              const y = sy(d.value);
              const h = Math.max(0, sy(0) - y);
              const r = Math.min(4, h, bw / 2);
              const path = `M${x},${sy(0)} V${y + r} Q${x},${y} ${x + r},${y} H${x + bw - r} Q${x + bw},${y} ${x + bw},${y + r} V${sy(0)} Z`;
              return (
                <g key={d.label}>
                  <rect x={M.left + i * slot} y={M.top} width={slot} height={H - M.top - M.bottom} fill="transparent"
                    tabIndex={0} onPointerEnter={() => setHover(i)} onPointerLeave={() => setHover(null)}
                    onFocus={() => setHover(i)} onBlur={() => setHover(null)} aria-label={`${d.label} ${d.value} ${unit}`} />
                  <path className="bar" d={path} fill={color} opacity={hover === null || hover === i ? 1 : 0.55}
                    pointerEvents="none" />
                  {(i === minI || i === maxI) && (
                    <text className="direct" x={x + bw / 2} y={y - 4} textAnchor="middle">{d.value.toFixed(0)}</text>
                  )}
                  <text x={x + bw / 2} y={H - M.bottom + 14} textAnchor="middle">{d.label}</text>
                </g>
              );
            })}
            <line x1={M.left} x2={W - M.right} y1={sy(0)} y2={sy(0)} stroke="var(--axis)" />
          </svg>
          {hover !== null && (
            <div className="tooltip" style={{ left: `${((M.left + hover * slot + slot / 2) / W) * 100}%`, top: 0,
              transform: "translateX(-50%)" }}>
              <div><strong>{data[hover].value.toFixed(1)} {unit}</strong> <span className="name">{data[hover].label}</span></div>
              {data[hover].note && <div className="name">{data[hover].note}</div>}
            </div>
          )}
        </>
      )}
    </div>
  );
}
