export type Point = { x: number; y: number; label: string };
export type Series = { name: string; points: Point[] };
export function Plot({
  series,
  xLabel,
  yLabel,
  active,
  diagonal = false,
  budgets,
}: {
  series: Series[];
  xLabel: string;
  yLabel: string;
  active?: Point;
  diagonal?: boolean;
  budgets?: number[];
}) {
  if (!series.some((s) => s.points.length))
    return <p role="status">No observations on this slice.</p>;
  const x = (value: number) => 43 + value * 302;
  const y = (value: number) => 180 - value * 157;
  const ticks = [0, 0.25, 0.5, 0.75, 1];
  return (
    <svg
      className="plot"
      viewBox="0 0 370 222"
      role="img"
      aria-label={yLabel + " by " + xLabel}
    >
      <text x="5" y="12" fontWeight="600">
        {yLabel}
      </text>
      {ticks.map((t) => (
        <g key={t}>
          <line x1={x(0)} y1={y(t)} x2={x(1)} y2={y(t)} stroke="#dce6ee" />
          <text x="33" y={y(t) + 4} textAnchor="end">
            {t * 100}%
          </text>
        </g>
      ))}
      {(budgets ?? ticks).map((t, i) => (
        <text
          key={t}
          textAnchor="middle"
          x={x(budgets ? i / Math.max(1, budgets.length - 1) : t)}
          y={199}
        >
          {budgets ? t : t * 100 + "%"}
        </text>
      ))}
      <text x={x(0.5)} y={219} textAnchor="middle" fontWeight="600">
        {xLabel}
      </text>
      {diagonal && (
        <line
          x1={x(0)}
          y1={y(0)}
          x2={x(1)}
          y2={y(1)}
          stroke="#72869a"
          strokeDasharray="4 4"
        />
      )}
      {series.map((s, i) => (
        <g key={s.name} color={i ? "#665baf" : "#007966"}>
          {!diagonal && (
            <polyline
              fill="none"
              stroke="currentColor"
              strokeWidth="2.4"
              points={s.points.map((p) => x(p.x) + "," + y(p.y)).join(" ")}
            />
          )}
          {s.points.map((p, j) => (
            <circle
              key={j}
              cx={x(p.x)}
              cy={y(p.y)}
              r={s.points.length > 20 ? 1.8 : 4}
              fill="currentColor"
            >
              <title>{s.name + " · " + p.label}</title>
            </circle>
          ))}
        </g>
      ))}
      {active && (
        <circle
          cx={x(active.x)}
          cy={y(active.y)}
          fill="white"
          r="5"
          stroke="#ba412e"
          strokeWidth="3"
        >
          <title>{active.label}</title>
        </circle>
      )}
    </svg>
  );
}
