import { useEffect, useRef, useState } from "react";
import {
  Loader2,
  Award,
  SlidersHorizontal,
  LayoutGrid,
  Layers,
  Link2,
  Unlink,
} from "lucide-react";

const MODEL_ORDER = [
  "LogisticRegression",
  "HistGradientBoosting",
  "RandomForest",
  "MLP_NeuralNet",
];

const MODEL_META = {
  LogisticRegression: {
    label: "Logistic Regression",
    short: "LR",
    color: "#0F766E",
    badge: "Winner",
  },
  HistGradientBoosting: {
    label: "HistGradientBoosting",
    short: "HGB",
    color: "#2563EB",
    badge: null,
  },
  RandomForest: {
    label: "Random Forest",
    short: "RF",
    color: "#D97706",
    badge: null,
  },
  MLP_NeuralNet: {
    label: "MLP Neural Net",
    short: "MLP",
    color: "#E11D48",
    badge: null,
  },
};

function findNearestThreshold(thresholds, curveTab, xv, yv) {
  if (!thresholds || !thresholds.length) return 0.4;
  let best = thresholds[0];
  let bestDist = Infinity;
  for (const r of thresholds) {
    let dist;
    if (curveTab === "roc") {
      const dx = 1 - r.specificity - xv;
      const dy = r.recall - yv;
      dist = dx * dx + dy * dy;
    } else if (curveTab === "pr") {
      const dx = r.recall - xv;
      const dy = r.precision - yv;
      dist = dx * dx + dy * dy;
    } else {
      dist = Math.abs(r.threshold - xv);
    }
    if (dist < bestDist) {
      bestDist = dist;
      best = r;
    }
  }
  return best.threshold;
}

function InteractiveCurveSVG({
  x,
  y,
  color,
  refCurve = null,
  curveTab,
  hLine = null,
  opPoint = null,
  threshold = 0.4,
  thresholds = [],
  xLabel,
  yLabel,
  onSnapThreshold,
}) {
  const svgRef = useRef(null);
  const [hoverIdx, setHoverIdx] = useState(null);

  const W = 270;
  const H = 190;
  const pad = { top: 10, right: 10, bottom: 28, left: 32 };
  const plotW = W - pad.left - pad.right;
  const plotH = H - pad.top - pad.bottom;

  const sx = (v) => pad.left + Math.max(0, Math.min(1, v)) * plotW;
  const sy = (v) => pad.top + (1 - Math.max(0, Math.min(1, v))) * plotH;
  const ticks = [0, 0.2, 0.4, 0.6, 0.8, 1.0];

  const getNearestIdx = (e) => {
    if (!svgRef.current || !x?.length) return null;
    const rect = svgRef.current.getBoundingClientRect();
    const mx = ((e.clientX - rect.left) / rect.width) * W;
    const my = ((e.clientY - rect.top) / rect.height) * H;
    if (
      mx < pad.left - 8 ||
      mx > W - pad.right + 8 ||
      my < pad.top - 8 ||
      my > H - pad.bottom + 8
    ) {
      return null;
    }
    let bestI = 0;
    let bestDist = Infinity;
    for (let i = 0; i < x.length; i++) {
      const dx = sx(x[i]) - mx;
      const dy = sy(y[i]) - my;
      const dist = dx * dx + dy * dy;
      if (dist < bestDist) {
        bestDist = dist;
        bestI = i;
      }
    }
    return bestI;
  };

  const handleMouseMove = (e) => {
    setHoverIdx(getNearestIdx(e));
  };

  const handleDoubleClick = (e) => {
    e.stopPropagation();
    const idx = getNearestIdx(e) ?? hoverIdx;
    if (idx === null || x[idx] === undefined || !onSnapThreshold) return;
    const snapped = findNearestThreshold(thresholds, curveTab, x[idx], y[idx]);
    onSnapThreshold(snapped);
  };

  const pts = x.map((xv, i) => `${sx(xv).toFixed(1)},${sy(y[i]).toFixed(1)}`).join(" ");
  const refPts = refCurve
    ? refCurve.x.map((xv, i) => `${sx(xv).toFixed(1)},${sy(refCurve.y[i]).toFixed(1)}`).join(" ")
    : null;

  const hovered =
    hoverIdx !== null && x[hoverIdx] !== undefined
      ? {
          xv: x[hoverIdx],
          yv: y[hoverIdx],
          px: sx(x[hoverIdx]),
          py: sy(y[hoverIdx]),
          thr: findNearestThreshold(thresholds, curveTab, x[hoverIdx], y[hoverIdx]),
        }
      : null;

  const hoverLabels =
    curveTab === "roc"
      ? ["FPR", "TPR"]
      : curveTab === "pr"
        ? ["Rec", "Prec"]
        : ["Pred", "Obs"];

  const tipW = 132;
  const tipH = 34;
  const tipX = hovered
    ? Math.max(
        pad.left + 2,
        Math.min(
          W - pad.right - tipW - 2,
          hovered.px + 8 + tipW > W - pad.right ? hovered.px - tipW - 8 : hovered.px + 8
        )
      )
    : 0;
  const tipY = hovered
    ? Math.max(
        pad.top + 2,
        Math.min(
          H - pad.bottom - tipH - 2,
          hovered.py - tipH - 6 < pad.top ? hovered.py + 8 : hovered.py - tipH - 6
        )
      )
    : 0;

  return (
    <svg
      ref={svgRef}
      viewBox={`0 0 ${W} ${H}`}
      onMouseMove={handleMouseMove}
      onMouseLeave={() => setHoverIdx(null)}
      onDoubleClick={handleDoubleClick}
      className="w-full max-w-[270px] mx-auto h-auto rounded-lg border border-slate-100 bg-slate-50/80 select-none cursor-crosshair"
    >
      {ticks.map((t) => (
        <g key={t}>
          <line x1={sx(t)} y1={pad.top} x2={sx(t)} y2={H - pad.bottom} stroke="#E2E8F0" strokeWidth="0.9" />
          <line x1={pad.left} y1={sy(t)} x2={W - pad.right} y2={sy(t)} stroke="#E2E8F0" strokeWidth="0.9" />
          <text x={sx(t)} y={H - pad.bottom + 11} textAnchor="middle" fontSize="8" fill="#64748B">
            {t.toFixed(1)}
          </text>
          <text x={pad.left - 4} y={sy(t) + 2.5} textAnchor="end" fontSize="8" fill="#64748B">
            {t.toFixed(1)}
          </text>
        </g>
      ))}

      {curveTab === "cal" && (
        <g>
          <rect
            x={sx(threshold)}
            y={pad.top}
            width={Math.max(0, sx(1) - sx(threshold))}
            height={plotH}
            fill={color}
            fillOpacity="0.07"
          />
          <line
            x1={sx(threshold)}
            y1={pad.top}
            x2={sx(threshold)}
            y2={H - pad.bottom}
            stroke={color}
            strokeWidth="1.4"
            strokeDasharray="3 2"
          />
        </g>
      )}

      {(curveTab === "roc" || curveTab === "cal") && (
        <line
          x1={sx(0)} y1={sy(0)} x2={sx(1)} y2={sy(1)}
          stroke="#94A3B8" strokeWidth="1" strokeDasharray="3 3"
        />
      )}

      {curveTab === "pr" && hLine !== null && (
        <line
          x1={pad.left} y1={sy(hLine)} x2={W - pad.right} y2={sy(hLine)}
          stroke="#94A3B8" strokeWidth="1" strokeDasharray="3 3"
        />
      )}

      {refPts && (
        <polyline
          fill="none"
          stroke="#0F766E"
          strokeWidth="1.1"
          strokeOpacity="0.35"
          strokeDasharray="3 2"
          points={refPts}
        />
      )}

      {curveTab === "roc" && x.length > 1 && (
        <polygon
          fill={color}
          fillOpacity="0.08"
          points={`${sx(x[0]).toFixed(1)},${sy(0).toFixed(1)} ${pts} ${sx(x[x.length - 1]).toFixed(1)},${sy(0).toFixed(1)}`}
        />
      )}

      <polyline fill="none" stroke={color} strokeWidth="2.1" strokeLinejoin="round" points={pts} />

      {curveTab === "cal" &&
        x.map((xv, i) => (
          <circle
            key={i}
            cx={sx(xv)}
            cy={sy(y[i])}
            r={hoverIdx === i ? "3.8" : "2.5"}
            fill={color}
            stroke="#FFFFFF"
            strokeWidth="1"
          />
        ))}

      {opPoint && curveTab !== "cal" && (
        <g style={{ pointerEvents: "none" }}>
          <line
            x1={sx(opPoint.x)} y1={sy(opPoint.y)} x2={sx(opPoint.x)} y2={H - pad.bottom}
            stroke={color} strokeWidth="0.9" strokeDasharray="2 2" strokeOpacity="0.55"
          />
          <line
            x1={pad.left} y1={sy(opPoint.y)} x2={sx(opPoint.x)} y2={sy(opPoint.y)}
            stroke={color} strokeWidth="0.9" strokeDasharray="2 2" strokeOpacity="0.55"
          />
          <circle cx={sx(opPoint.x)} cy={sy(opPoint.y)} r="6" fill={color} fillOpacity="0.22" />
          <circle cx={sx(opPoint.x)} cy={sy(opPoint.y)} r="3.4" fill={color} stroke="#FFFFFF" strokeWidth="1.5" />
        </g>
      )}

      {hovered && (
        <g style={{ pointerEvents: "none" }}>
          <line
            x1={hovered.px} y1={pad.top} x2={hovered.px} y2={H - pad.bottom}
            stroke="#334155" strokeWidth="0.9" strokeDasharray="2 2" strokeOpacity="0.45"
          />
          <line
            x1={pad.left} y1={hovered.py} x2={W - pad.right} y2={hovered.py}
            stroke="#334155" strokeWidth="0.9" strokeDasharray="2 2" strokeOpacity="0.45"
          />
          <circle cx={hovered.px} cy={hovered.py} r="3.8" fill="#0F172A" stroke="#FFFFFF" strokeWidth="1.5" />
          <rect x={tipX} y={tipY} width={tipW} height={tipH} rx="5" fill="#0F172A" fillOpacity="0.94" />
          <text x={tipX + 6} y={tipY + 13} fontSize="8.3" fontFamily="monospace" fontWeight="700" fill="#FFFFFF">
            {hoverLabels[0]} {(hovered.xv * 100).toFixed(1)}% · {hoverLabels[1]} {(hovered.yv * 100).toFixed(1)}%
          </text>
          <text x={tipX + 6} y={tipY + 26} fontSize="8" fontFamily="monospace" fill="#5EEAD4">
            2×click → set τ={hovered.thr.toFixed(2)}
          </text>
        </g>
      )}

      <text x={pad.left + plotW / 2} y={H - 5} textAnchor="middle" fontSize="8.5" fontWeight="600" fill="#475569">
        {xLabel}
      </text>
      <text
        x={10} y={pad.top + plotH / 2} textAnchor="middle" fontSize="8.5" fontWeight="600" fill="#475569"
        transform={`rotate(-90 10 ${pad.top + plotH / 2})`}
      >
        {yLabel}
      </text>
    </svg>
  );
}

function OverlayCompareSVG({ series, curveTab, hLine, selectedModel, onSnapSelected, xLabel, yLabel }) {
  const svgRef = useRef(null);
  const [hoverX, setHoverX] = useState(null);

  const W = 540;
  const H = 250;
  const pad = { top: 14, right: 16, bottom: 36, left: 42 };
  const plotW = W - pad.left - pad.right;
  const plotH = H - pad.top - pad.bottom;

  const sx = (v) => pad.left + Math.max(0, Math.min(1, v)) * plotW;
  const sy = (v) => pad.top + (1 - Math.max(0, Math.min(1, v))) * plotH;
  const ticks = [0, 0.2, 0.4, 0.6, 0.8, 1.0];

  const handleMouseMove = (e) => {
    if (!svgRef.current) return;
    const rect = svgRef.current.getBoundingClientRect();
    const mx = ((e.clientX - rect.left) / rect.width) * W;
    if (mx < pad.left || mx > W - pad.right) {
      setHoverX(null);
      return;
    }
    setHoverX((mx - pad.left) / plotW);
  };

  const snapRows =
    hoverX !== null
      ? series.map((s) => {
          let bi = 0;
          let bd = Infinity;
          for (let i = 0; i < s.x.length; i++) {
            const d = Math.abs(s.x[i] - hoverX);
            if (d < bd) {
              bd = d;
              bi = i;
            }
          }
          return { ...s, hx: s.x[bi], hy: s.y[bi] };
        })
      : [];

  const handleDoubleClick = () => {
    if (hoverX === null) return;
    const target = snapRows.find((r) => r.name === selectedModel) || snapRows[0];
    if (!target) return;
    const snapped = findNearestThreshold(target.thresholds, curveTab, target.hx, target.hy);
    onSnapSelected(target.name, snapped);
  };

  return (
    <div className="space-y-2.5 max-w-2xl mx-auto">
      <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
        <div className="flex flex-wrap gap-3">
          {series.map((s) => (
            <span key={s.name} className="inline-flex items-center gap-1.5 font-medium text-slate-700 tabular-nums">
              <span className="w-2.5 h-2.5 rounded-full" style={{ backgroundColor: s.color }} />
              {s.legend}
            </span>
          ))}
        </div>
        {hoverX !== null && (
          <div className="flex flex-wrap gap-2.5 font-mono text-[10px] bg-slate-900 text-white px-2 py-0.5 rounded-md tabular-nums">
            {snapRows.map((r) => (
              <span key={r.name}>
                {MODEL_META[r.name]?.short}: {(r.hy * 100).toFixed(1)}%
              </span>
            ))}
          </div>
        )}
      </div>

      <svg
        ref={svgRef}
        viewBox={`0 0 ${W} ${H}`}
        onMouseMove={handleMouseMove}
        onMouseLeave={() => setHoverX(null)}
        onDoubleClick={handleDoubleClick}
        className="w-full h-auto rounded-xl border border-slate-100 bg-slate-50/70 cursor-crosshair select-none"
      >
        {ticks.map((t) => (
          <g key={t}>
            <line x1={sx(t)} y1={pad.top} x2={sx(t)} y2={H - pad.bottom} stroke="#E2E8F0" strokeWidth="1" />
            <line x1={pad.left} y1={sy(t)} x2={W - pad.right} y2={sy(t)} stroke="#E2E8F0" strokeWidth="1" />
            <text x={sx(t)} y={H - pad.bottom + 13} textAnchor="middle" fontSize="9" fill="#64748B">{t.toFixed(1)}</text>
            <text x={pad.left - 6} y={sy(t) + 3} textAnchor="end" fontSize="9" fill="#64748B">{t.toFixed(1)}</text>
          </g>
        ))}

        {(curveTab === "roc" || curveTab === "cal") && (
          <line x1={sx(0)} y1={sy(0)} x2={sx(1)} y2={sy(1)} stroke="#94A3B8" strokeWidth="1.1" strokeDasharray="4 4" />
        )}
        {curveTab === "pr" && hLine !== null && (
          <line x1={pad.left} y1={sy(hLine)} x2={W - pad.right} y2={sy(hLine)} stroke="#94A3B8" strokeWidth="1.1" strokeDasharray="4 4" />
        )}

        {series.map((s) => {
          const pts = s.x.map((xv, i) => `${sx(xv).toFixed(1)},${sy(s.y[i]).toFixed(1)}`).join(" ");
          return (
            <g key={s.name}>
              <polyline
                fill="none"
                stroke={s.color}
                strokeWidth={s.name === selectedModel ? "2.6" : "1.8"}
                strokeOpacity={s.name === selectedModel ? "1" : "0.7"}
                strokeLinejoin="round"
                points={pts}
              />
              {s.opPoint && curveTab !== "cal" && (
                <circle cx={sx(s.opPoint.x)} cy={sy(s.opPoint.y)} r="4" fill={s.color} stroke="#FFFFFF" strokeWidth="1.6" />
              )}
            </g>
          );
        })}

        {hoverX !== null && (
          <g style={{ pointerEvents: "none" }}>
            <line x1={sx(hoverX)} y1={pad.top} x2={sx(hoverX)} y2={H - pad.bottom} stroke="#0F172A" strokeWidth="1" strokeDasharray="3 3" strokeOpacity="0.45" />
            {snapRows.map((r) => (
              <circle key={r.name} cx={sx(r.hx)} cy={sy(r.hy)} r="3.5" fill={r.color} stroke="#0F172A" strokeWidth="1.2" />
            ))}
          </g>
        )}

        <text x={pad.left + plotW / 2} y={H - 6} textAnchor="middle" fontSize="10" fontWeight="600" fill="#334155">{xLabel}</text>
        <text
          x={12} y={pad.top + plotH / 2} textAnchor="middle" fontSize="10" fontWeight="600" fill="#334155"
          transform={`rotate(-90 12 ${pad.top + plotH / 2})`}
        >
          {yLabel}
        </text>
      </svg>
    </div>
  );
}

export default function BenchmarkDashboard() {
  const [data, setData] = useState(null);
  const [error, setError] = useState(null);
  const [tier, setTier] = useState("T3_Parent_Full");
  const [mode, setMode] = useState("weighted");
  const [curveTab, setCurveTab] = useState("roc");
  const [viewLayout, setViewLayout] = useState("grid");
  const [selectedModel, setSelectedModel] = useState("LogisticRegression");
  const [syncAll, setSyncAll] = useState(true);
  const [modelThresholds, setModelThresholds] = useState({
    LogisticRegression: 0.4,
    HistGradientBoosting: 0.4,
    RandomForest: 0.4,
    MLP_NeuralNet: 0.4,
  });
  const [lastSnap, setLastSnap] = useState(null);

  useEffect(() => {
    fetch("/api/v1/benchmarks")
      .then((r) => {
        if (!r.ok) throw new Error(`Benchmarks API HTTP ${r.status}`);
        return r.json();
      })
      .then((json) => {
        setData(json);
        if (!json.curves.tiers["T3_Parent_Full"]) {
          setTier(Object.keys(json.curves.tiers)[0]);
        }
      })
      .catch((err) => setError(err.message));
  }, []);

  if (error) {
    return (
      <div className="rounded-2xl border border-rose-200 bg-rose-50 p-6 text-sm text-rose-800">
        Failed to load benchmarks: {error}
      </div>
    );
  }

  if (!data) {
    return (
      <div className="flex items-center justify-center gap-2 py-16 text-slate-500">
        <Loader2 className="w-5 h-5 animate-spin text-teal-700" /> Loading interactive 4-model lab...
      </div>
    );
  }

  const m = data.production_metrics;
  const tierLabels = data.curves.tier_labels;
  const tierData = data.curves.tiers[tier];
  const modelsDict = tierData.models;
  const modelNames = [
    ...MODEL_ORDER.filter((k) => modelsDict[k]),
    ...Object.keys(modelsDict).filter((k) => !MODEL_ORDER.includes(k)),
  ];
  const prev = tierData[`prevalence_${mode}`];

  const getCurveXY = (md) => {
    if (curveTab === "roc") return { x: md.roc.fpr, y: md.roc.tpr };
    if (curveTab === "pr") return { x: md.pr.recall, y: md.pr.precision };
    return { x: md.calibration.mean_pred, y: md.calibration.frac_pos };
  };

  const getThrRow = (md, thrVal) =>
    md.thresholds.reduce((best, cur) =>
      Math.abs(cur.threshold - thrVal) < Math.abs(best.threshold - thrVal) ? cur : best
    );

  const axisLabels =
    curveTab === "roc"
      ? { x: "FPR (1 − Spec)", y: "TPR (Recall)" }
      : curveTab === "pr"
        ? { x: "Recall", y: "Precision" }
        : { x: "Mean Pred.", y: "Observed" };

  const lrCurve = modelsDict.LogisticRegression
    ? getCurveXY(modelsDict.LogisticRegression[mode])
    : null;

  const activeThreshold = modelThresholds[selectedModel] ?? 0.4;

  const handleSliderChange = (newVal) => {
    setLastSnap(null);
    if (syncAll) {
      const next = {};
      for (const name of modelNames) next[name] = newVal;
      setModelThresholds(next);
    } else {
      setModelThresholds((prevMap) => ({ ...prevMap, [selectedModel]: newVal }));
    }
  };

  const handleCurveDoubleClick = (modelName, snappedThr) => {
    setSelectedModel(modelName);
    setSyncAll(false);
    setModelThresholds((prevMap) => ({ ...prevMap, [modelName]: snappedThr }));
    setLastSnap({ model: MODEL_META[modelName]?.short || modelName, thr: snappedThr });
  };

  const toggleSyncAll = () => {
    if (!syncAll) {
      const next = {};
      for (const name of modelNames) next[name] = activeThreshold;
      setModelThresholds(next);
      setLastSnap(null);
    }
    setSyncAll((s) => !s);
  };

  const modelCards = modelNames.map((name) => {
    const md = modelsDict[name][mode];
    const meta = MODEL_META[name] || { label: name, short: name, color: "#64748B", badge: null };
    const xy = getCurveXY(md);
    const curThr = modelThresholds[name] ?? 0.4;
    const thrRow = getThrRow(md, curThr);
    const opPoint =
      curveTab === "roc"
        ? { x: 1 - thrRow.specificity, y: thrRow.recall }
        : curveTab === "pr"
          ? { x: thrRow.recall, y: thrRow.precision }
          : null;
    const legend =
      curveTab === "roc"
        ? `${meta.short} (${md.roc_auc.toFixed(4)})`
        : curveTab === "pr"
          ? `${meta.short} (${md.pr_auc.toFixed(4)})`
          : `${meta.short} (Brier ${md.brier.toFixed(4)})`;

    return { name, meta, md, xy, thrRow, opPoint, legend };
  });

  const activeMeta = MODEL_META[selectedModel] || { label: selectedModel, short: selectedModel, color: "#0F766E" };

  return (
    <div className="space-y-3">
      {/* Compact Sticky Parameter & Control Bar */}
      <div className="sticky top-16 z-10 rounded-xl border border-slate-200/90 bg-white/95 backdrop-blur-xs p-3 shadow-sm space-y-2.5">
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-2.5 items-center">
          {/* Tier */}
          <div className="lg:col-span-4">
            <select
              value={tier}
              onChange={(e) => setTier(e.target.value)}
              aria-label="Feature Tier"
              className="w-full rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 text-xs font-semibold text-slate-900 focus:border-teal-600 focus:outline-none"
            >
              {Object.entries(tierLabels).map(([k, lbl]) => (
                <option key={k} value={k}>{lbl}</option>
              ))}
            </select>
          </div>

          {/* Curve Type */}
          <div className="lg:col-span-3 grid grid-cols-3 p-0.5 rounded-lg bg-slate-100 border border-slate-200">
            {[
              { id: "roc", label: "ROC" },
              { id: "pr", label: "PR" },
              { id: "cal", label: "Calib." },
            ].map((t) => (
              <button
                key={t.id}
                type="button"
                onClick={() => setCurveTab(t.id)}
                className={`py-1 rounded-md text-xs font-semibold transition cursor-pointer ${
                  curveTab === t.id ? "bg-white text-teal-800 shadow-2xs" : "text-slate-600 hover:text-slate-900"
                }`}
              >
                {t.label}
              </button>
            ))}
          </div>

          {/* Weighting */}
          <div className="lg:col-span-3 grid grid-cols-2 p-0.5 rounded-lg bg-slate-100 border border-slate-200">
            {[
              { id: "weighted", label: "Weighted" },
              { id: "unweighted", label: "Unweighted" },
            ].map((opt) => (
              <button
                key={opt.id}
                type="button"
                onClick={() => setMode(opt.id)}
                className={`py-1 rounded-md text-xs font-semibold transition cursor-pointer ${
                  mode === opt.id ? "bg-white text-teal-800 shadow-2xs" : "text-slate-600 hover:text-slate-900"
                }`}
              >
                {opt.label}
              </button>
            ))}
          </div>

          {/* 2x2 vs Overlay */}
          <div className="lg:col-span-2 grid grid-cols-2 p-0.5 rounded-lg bg-slate-100 border border-slate-200">
            <button
              type="button"
              onClick={() => setViewLayout("grid")}
              className={`py-1 rounded-md text-xs font-semibold flex items-center justify-center gap-1 transition cursor-pointer ${
                viewLayout === "grid" ? "bg-white text-teal-800 shadow-2xs" : "text-slate-600"
              }`}
            >
              <LayoutGrid className="w-3 h-3" /> 2×2
            </button>
            <button
              type="button"
              onClick={() => setViewLayout("overlay")}
              className={`py-1 rounded-md text-xs font-semibold flex items-center justify-center gap-1 transition cursor-pointer ${
                viewLayout === "overlay" ? "bg-white text-teal-800 shadow-2xs" : "text-slate-600"
              }`}
            >
              <Layers className="w-3 h-3" /> Overlay
            </button>
          </div>
        </div>

        {/* Live Threshold Parameter Row (Two-Way Synced with Curve Double-Click) */}
        <div className="pt-2 border-t border-slate-100 flex flex-col lg:flex-row lg:items-center gap-3">
          <div className="flex items-center gap-2.5 flex-1">
            <SlidersHorizontal className="w-3.5 h-3.5 text-teal-700 shrink-0" />
            <span className="text-xs font-semibold text-slate-700 whitespace-nowrap">
              {syncAll ? "All 4 Models τ:" : `${activeMeta.short} τ:`}
            </span>
            <input
              type="range"
              min={0.1}
              max={0.9}
              step={0.05}
              value={activeThreshold}
              onChange={(e) => handleSliderChange(Number(e.target.value))}
              className="flex-1 accent-teal-700 cursor-pointer"
            />
            <span
              className="font-mono text-xs font-bold px-2 py-0.5 rounded border tabular-nums shrink-0"
              style={{
                borderColor: syncAll ? "#0F766E" : activeMeta.color,
                color: syncAll ? "#0F766E" : activeMeta.color,
                backgroundColor: "#F8FAFC",
              }}
            >
              {activeThreshold.toFixed(2)}
            </span>
          </div>

          <div className="flex flex-wrap items-center gap-1.5">
            {modelCards.map(({ name, meta, thrRow }) => {
              const active = selectedModel === name;
              return (
                <button
                  key={name}
                  type="button"
                  onClick={() => setSelectedModel(name)}
                  className={`px-2 py-1 rounded-md border text-[11px] font-semibold flex items-center gap-1 transition cursor-pointer tabular-nums ${
                    active
                      ? "border-slate-800 bg-slate-900 text-white"
                      : "border-slate-200 bg-white text-slate-700 hover:border-slate-300"
                  }`}
                >
                  <span className="w-2 h-2 rounded-full" style={{ backgroundColor: meta.color }} />
                  {meta.short}
                  {!syncAll && <span className="opacity-75 font-mono">{thrRow.threshold.toFixed(2)}</span>}
                </button>
              );
            })}

            <button
              type="button"
              onClick={toggleSyncAll}
              title={syncAll ? "Switch to per-model thresholds" : "Sync all 4 models to current threshold"}
              className={`px-2 py-1 rounded-md border text-[11px] font-semibold flex items-center gap-1 transition cursor-pointer ${
                syncAll
                  ? "border-teal-600 bg-teal-50 text-teal-800"
                  : "border-amber-300 bg-amber-50 text-amber-800"
              }`}
            >
              {syncAll ? <Link2 className="w-3 h-3" /> : <Unlink className="w-3 h-3" />}
              {syncAll ? "Synced" : "Per-Model"}
            </button>
          </div>
        </div>

        {/* Slim Status / Hint Strip */}
        <div className="flex flex-wrap items-center justify-between gap-2 text-[11px] text-slate-500 tabular-nums">
          <span>
            <strong>Prod LR:</strong> AUC {m.roc_auc_weighted.toFixed(4)} · ECE {m.ece_weighted.toFixed(4)} ·
            n={tierData.n.toLocaleString()} · Base {(prev * 100).toFixed(1)}%
          </span>
          <span className="text-teal-800 font-medium">
            {lastSnap
              ? `Snapped ${lastSnap.model} to τ = ${lastSnap.thr.toFixed(2)} (double-click any curve point to adjust)`
              : "Tip: Hover for exact values · Double-click any curve point to snap that model's τ"}
          </span>
        </div>
      </div>

      {/* Compact 2x2 Model Grid (Curves Left | Live Metrics + Mini CM Right) */}
      {viewLayout === "grid" ? (
        <div className="grid grid-cols-1 lg:grid-cols-2 gap-3">
          {modelCards.map(({ name, meta, md, xy, thrRow, opPoint }) => {
            const isSelected = selectedModel === name;
            return (
              <div
                key={name}
                onClick={() => setSelectedModel(name)}
                className={`rounded-xl border bg-white p-3 shadow-xs transition cursor-pointer space-y-2 ${
                  isSelected
                    ? "border-teal-600 ring-2 ring-teal-600/15"
                    : "border-slate-200/90 hover:border-slate-300"
                }`}
              >
                {/* Slim Card Header */}
                <div className="flex items-center justify-between gap-2 border-b border-slate-100 pb-1.5">
                  <div className="flex items-center gap-1.5 min-w-0">
                    <span className="w-2.5 h-2.5 rounded-full shrink-0" style={{ backgroundColor: meta.color }} />
                    <h3 className="text-xs font-bold text-slate-900 truncate">{meta.label}</h3>
                    {meta.badge && (
                      <span className="inline-flex items-center gap-0.5 px-1.5 py-0.5 rounded-full text-[9px] font-bold bg-teal-50 text-teal-800 border border-teal-200 shrink-0">
                        <Award className="w-2.5 h-2.5" /> {meta.badge}
                      </span>
                    )}
                  </div>
                  <div className="flex items-center gap-1.5 font-mono text-[10px] tabular-nums shrink-0">
                    <span className="px-1.5 py-0.5 rounded bg-slate-100 text-slate-800 font-semibold">
                      AUC {md.roc_auc.toFixed(4)}
                    </span>
                    <span className="text-slate-500 hidden sm:inline">Brier {md.brier.toFixed(4)}</span>
                    <span
                      className="px-1.5 py-0.5 rounded font-bold text-white"
                      style={{ backgroundColor: meta.color }}
                    >
                      τ={thrRow.threshold.toFixed(2)}
                    </span>
                  </div>
                </div>

                {/* Compact Side-by-Side Body: Small Curve Left | Live Metrics + CM Right */}
                <div className="grid grid-cols-12 gap-2.5 items-center">
                  <div className="col-span-7">
                    <InteractiveCurveSVG
                      x={xy.x}
                      y={xy.y}
                      color={meta.color}
                      refCurve={name !== "LogisticRegression" ? lrCurve : null}
                      curveTab={curveTab}
                      hLine={prev}
                      opPoint={opPoint}
                      threshold={thrRow.threshold}
                      thresholds={md.thresholds}
                      xLabel={axisLabels.x}
                      yLabel={axisLabels.y}
                      onSnapThreshold={(snapped) => handleCurveDoubleClick(name, snapped)}
                    />
                  </div>

                  <div className="col-span-5 space-y-2 tabular-nums">
                    {/* 2x2 Live Rates */}
                    <div className="grid grid-cols-2 gap-1.5 text-center">
                      {[
                        { k: "Recall", v: `${(thrRow.recall * 100).toFixed(1)}%` },
                        { k: "Prec.", v: `${(thrRow.precision * 100).toFixed(1)}%` },
                        { k: "Spec.", v: `${(thrRow.specificity * 100).toFixed(1)}%` },
                        { k: "Flagged", v: `${thrRow.flagged_pct.toFixed(1)}%` },
                      ].map((st) => (
                        <div key={st.k} className="rounded-md bg-slate-50 border border-slate-100 py-1 px-1">
                          <p className="text-[9px] font-bold uppercase text-slate-500 leading-none">{st.k}</p>
                          <p className="text-xs font-bold text-slate-900 mt-0.5">{st.v}</p>
                        </div>
                      ))}
                    </div>

                    {/* Compact 2x2 Confusion Matrix */}
                    <div className="grid grid-cols-2 gap-1 text-center text-[10px]">
                      <div className="rounded bg-sky-50 border border-sky-200/80 py-1">
                        <span className="text-[8px] font-bold text-sky-700 block leading-none">TP</span>
                        <span className="font-mono font-bold text-sky-950">{Math.round(thrRow.tp).toLocaleString()}</span>
                      </div>
                      <div className="rounded bg-amber-50 border border-amber-200/80 py-1">
                        <span className="text-[8px] font-bold text-amber-700 block leading-none">FP</span>
                        <span className="font-mono font-bold text-amber-950">{Math.round(thrRow.fp).toLocaleString()}</span>
                      </div>
                      <div className="rounded bg-rose-50 border border-rose-200/80 py-1">
                        <span className="text-[8px] font-bold text-rose-700 block leading-none">FN</span>
                        <span className="font-mono font-bold text-rose-950">{Math.round(thrRow.fn).toLocaleString()}</span>
                      </div>
                      <div className="rounded bg-teal-50 border border-teal-200/80 py-1">
                        <span className="text-[8px] font-bold text-teal-700 block leading-none">TN</span>
                        <span className="font-mono font-bold text-teal-950">{Math.round(thrRow.tn).toLocaleString()}</span>
                      </div>
                    </div>

                    <div className="flex items-center justify-between text-[10px] px-1 text-slate-600">
                      <span>PR-AUC {md.pr_auc.toFixed(3)}</span>
                      <span className="font-semibold text-teal-800">F1 {thrRow.f1.toFixed(3)}</span>
                    </div>
                  </div>
                </div>
              </div>
            );
          })}
        </div>
      ) : (
        <div className="rounded-xl border border-slate-200/90 bg-white p-4 shadow-xs">
          <OverlayCompareSVG
            series={modelCards.map((c) => ({
              name: c.name,
              color: c.meta.color,
              legend: c.legend,
              x: c.xy.x,
              y: c.xy.y,
              opPoint: c.opPoint,
              thresholds: c.md.thresholds,
            }))}
            curveTab={curveTab}
            hLine={prev}
            selectedModel={selectedModel}
            onSnapSelected={handleCurveDoubleClick}
            xLabel={axisLabels.x}
            yLabel={axisLabels.y}
          />
        </div>
      )}

      {/* Compact Live Scorecard Table */}
      <div className="rounded-xl border border-slate-200/90 bg-white p-4 shadow-xs">
        <div className="overflow-x-auto">
          <table className="w-full text-xs text-left">
            <thead>
              <tr className="border-b border-slate-200 text-[10px] uppercase tracking-wider text-slate-500">
                <th className="py-1.5 pr-3">Model Family</th>
                <th className="py-1.5 px-2 text-right">τ</th>
                <th className="py-1.5 px-2 text-right">ROC-AUC ↑</th>
                <th className="py-1.5 px-2 text-right">PR-AUC ↑</th>
                <th className="py-1.5 px-2 text-right">Brier ↓</th>
                <th className="py-1.5 px-2 text-right">Recall</th>
                <th className="py-1.5 px-2 text-right">Precision</th>
                <th className="py-1.5 px-2 text-right">F1</th>
                <th className="py-1.5 pl-2 text-right">Flagged</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100 tabular-nums">
              {modelCards.map(({ name, meta, md, thrRow }) => {
                const isSelected = selectedModel === name;
                return (
                  <tr
                    key={name}
                    onClick={() => setSelectedModel(name)}
                    className={`cursor-pointer transition ${
                      isSelected ? "bg-teal-50/60" : "hover:bg-slate-50"
                    }`}
                  >
                    <td className="py-2 pr-3 font-semibold text-slate-900 flex items-center gap-2">
                      <span className="w-2 h-2 rounded-full shrink-0" style={{ backgroundColor: meta.color }} />
                      <span>{meta.label}</span>
                    </td>
                    <td className="py-2 px-2 text-right font-mono font-bold text-slate-800">{thrRow.threshold.toFixed(2)}</td>
                    <td className="py-2 px-2 text-right font-bold text-slate-900">{md.roc_auc.toFixed(4)}</td>
                    <td className="py-2 px-2 text-right text-slate-700">{md.pr_auc.toFixed(4)}</td>
                    <td className="py-2 px-2 text-right text-slate-700">{md.brier.toFixed(4)}</td>
                    <td className="py-2 px-2 text-right text-slate-800">{(thrRow.recall * 100).toFixed(1)}%</td>
                    <td className="py-2 px-2 text-right text-slate-800">{(thrRow.precision * 100).toFixed(1)}%</td>
                    <td className="py-2 px-2 text-right font-semibold text-teal-800">{thrRow.f1.toFixed(4)}</td>
                    <td className="py-2 pl-2 text-right text-slate-700">{thrRow.flagged_pct.toFixed(1)}%</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
}
