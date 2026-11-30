import { useEffect, useState } from "react";
import { Loader2, Award, SlidersHorizontal, TrendingUp } from "lucide-react";

const MODEL_META = {
  LogisticRegression: { label: "Logistic Regression", color: "#0F766E", badge: "Production Winner" },
  HistGradientBoosting: { label: "HistGradientBoosting", color: "#2563EB", badge: null },
  RandomForest: { label: "Random Forest", color: "#D97706", badge: null },
  MLP_NeuralNet: { label: "MLP Neural Net", color: "#E11D48", badge: null },
};

function CurveSVG({ title, xLabel, yLabel, series, diag = false, hLine = null, showPoints = false }) {
  const W = 560;
  const H = 320;
  const pad = { top: 20, right: 20, bottom: 44, left: 52 };
  const plotW = W - pad.left - pad.right;
  const plotH = H - pad.top - pad.bottom;

  const sx = (v) => pad.left + Math.max(0, Math.min(1, v)) * plotW;
  const sy = (v) => pad.top + (1 - Math.max(0, Math.min(1, v))) * plotH;
  const ticks = [0, 0.2, 0.4, 0.6, 0.8, 1.0];

  return (
    <div className="space-y-3">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <h4 className="text-sm font-semibold text-slate-900">{title}</h4>
        <div className="flex flex-wrap gap-3 text-xs">
          {series.map((s) => (
            <span key={s.name} className="inline-flex items-center gap-1.5 text-slate-700 font-medium tabular-nums">
              <span className="w-2.5 h-2.5 rounded-full" style={{ backgroundColor: s.color }} />
              {s.legend}
            </span>
          ))}
        </div>
      </div>

      <svg viewBox={`0 0 ${W} ${H}`} className="w-full h-auto rounded-xl border border-slate-100 bg-slate-50/50">
        {ticks.map((t) => (
          <g key={t}>
            <line x1={sx(t)} y1={pad.top} x2={sx(t)} y2={H - pad.bottom} stroke="#E2E8F0" strokeWidth="1" />
            <line x1={pad.left} y1={sy(t)} x2={W - pad.right} y2={sy(t)} stroke="#E2E8F0" strokeWidth="1" />
            <text x={sx(t)} y={H - pad.bottom + 16} textAnchor="middle" fontSize="10" fill="#64748B">
              {t.toFixed(1)}
            </text>
            <text x={pad.left - 8} y={sy(t) + 3} textAnchor="end" fontSize="10" fill="#64748B">
              {t.toFixed(1)}
            </text>
          </g>
        ))}

        {diag && (
          <line
            x1={sx(0)} y1={sy(0)} x2={sx(1)} y2={sy(1)}
            stroke="#94A3B8" strokeWidth="1.2" strokeDasharray="5 4"
          />
        )}

        {hLine !== null && (
          <g>
            <line
              x1={pad.left} y1={sy(hLine)} x2={W - pad.right} y2={sy(hLine)}
              stroke="#94A3B8" strokeWidth="1.2" strokeDasharray="5 4"
            />
            <text x={W - pad.right - 4} y={sy(hLine) - 5} textAnchor="end" fontSize="10" fill="#64748B">
              Base rate ({(hLine * 100).toFixed(1)}%)
            </text>
          </g>
        )}

        {series.map((s) => {
          const pts = s.x.map((xv, i) => `${sx(xv).toFixed(1)},${sy(s.y[i]).toFixed(1)}`).join(" ");
          return (
            <g key={s.name}>
              <polyline fill="none" stroke={s.color} strokeWidth="2.4" strokeLinejoin="round" points={pts} />
              {showPoints &&
                s.x.map((xv, i) => (
                  <circle key={i} cx={sx(xv)} cy={sy(s.y[i])} r="3.5" fill={s.color} stroke="#FFFFFF" strokeWidth="1" />
                ))}
            </g>
          );
        })}

        <text x={pad.left + plotW / 2} y={H - 8} textAnchor="middle" fontSize="11" fontWeight="600" fill="#334155">
          {xLabel}
        </text>
        <text
          x={14} y={pad.top + plotH / 2} textAnchor="middle" fontSize="11" fontWeight="600" fill="#334155"
          transform={`rotate(-90 14 ${pad.top + plotH / 2})`}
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
  const [thrModel, setThrModel] = useState("LogisticRegression");
  const [threshold, setThreshold] = useState(0.4);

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
        <Loader2 className="w-5 h-5 animate-spin text-teal-700" /> Loading 4-model benchmark curves...
      </div>
    );
  }

  const m = data.production_metrics;
  const tierLabels = data.curves.tier_labels;
  const tierData = data.curves.tiers[tier];
  const modelsDict = tierData.models;
  const modelNames = Object.keys(modelsDict);
  const prev = tierData[`prevalence_${mode}`];

  const rocSeries = modelNames.map((name) => {
    const md = modelsDict[name][mode];
    const meta = MODEL_META[name] || { label: name, color: "#64748B" };
    return {
      name,
      color: meta.color,
      legend: `${meta.label} (${md.roc_auc.toFixed(4)})`,
      x: md.roc.fpr,
      y: md.roc.tpr,
    };
  });

  const prSeries = modelNames.map((name) => {
    const md = modelsDict[name][mode];
    const meta = MODEL_META[name] || { label: name, color: "#64748B" };
    return {
      name,
      color: meta.color,
      legend: `${meta.label} (${md.pr_auc.toFixed(4)})`,
      x: md.pr.recall,
      y: md.pr.precision,
    };
  });

  const calSeries = modelNames.map((name) => {
    const md = modelsDict[name][mode];
    const meta = MODEL_META[name] || { label: name, color: "#64748B" };
    return {
      name,
      color: meta.color,
      legend: `${meta.label} (Brier ${md.brier.toFixed(4)})`,
      x: md.calibration.mean_pred,
      y: md.calibration.frac_pos,
    };
  });

  const thrList = modelsDict[thrModel][mode].thresholds;
  const thrRow = thrList.reduce((best, cur) =>
    Math.abs(cur.threshold - threshold) < Math.abs(best.threshold - threshold) ? cur : best
  );

  return (
    <div className="space-y-6">
      {/* 1. Production KPI Strip */}
      <div className="grid grid-cols-2 lg:grid-cols-4 gap-4">
        {[
          { label: "Weighted ROC-AUC", val: m.roc_auc_weighted.toFixed(4), sub: "15-question production model" },
          { label: "Unweighted ROC-AUC", val: m.roc_auc_unweighted.toFixed(4), sub: `±${m.roc_auc_fold_sd.toFixed(4)} across 5 PSU folds` },
          { label: "Weighted PR-AUC", val: m.pr_auc_weighted.toFixed(4), sub: "Base rate 38.51% (≥5 µg/dL)" },
          { label: "Calibration (ECE / Brier)", val: `${m.ece_weighted.toFixed(4)}`, sub: `Weighted Brier: ${m.brier_weighted.toFixed(4)}` },
        ].map((kpi) => (
          <div key={kpi.label} className="rounded-2xl border border-slate-200/90 bg-white p-4 shadow-xs">
            <p className="text-[11px] font-bold uppercase tracking-wider text-slate-500">{kpi.label}</p>
            <p className="text-2xl font-bold text-slate-900 mt-1 tabular-nums">{kpi.val}</p>
            <p className="text-xs text-slate-500 mt-1">{kpi.sub}</p>
          </div>
        ))}
      </div>

      {/* 2. Controls + 4-Model Table */}
      <div className="rounded-2xl border border-slate-200/90 bg-white p-6 shadow-xs space-y-5">
        <div className="flex flex-col md:flex-row md:items-end justify-between gap-4 border-b border-slate-100 pb-4">
          <div className="flex-1">
            <label className="block text-[11px] font-bold uppercase tracking-wider text-teal-700 mb-1.5">
              Feature Tier / Experiment
            </label>
            <select
              value={tier}
              onChange={(e) => setTier(e.target.value)}
              className="w-full max-w-md rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm text-slate-900 focus:border-teal-600 focus:outline-none"
            >
              {Object.entries(tierLabels).map(([k, lbl]) => (
                <option key={k} value={k}>{lbl}</option>
              ))}
            </select>
          </div>

          <div>
            <span className="block text-[11px] font-bold uppercase tracking-wider text-slate-500 mb-1.5">
              Evaluation Mode
            </span>
            <div className="inline-flex p-1 rounded-lg bg-slate-100 border border-slate-200">
              {[
                { id: "weighted", label: "Survey-Weighted" },
                { id: "unweighted", label: "Unweighted" },
              ].map((opt) => (
                <button
                  key={opt.id}
                  onClick={() => setMode(opt.id)}
                  className={`px-3 py-1.5 rounded-md text-xs font-semibold transition cursor-pointer ${
                    mode === opt.id ? "bg-white text-teal-800 shadow-2xs" : "text-slate-600 hover:text-slate-900"
                  }`}
                >
                  {opt.label}
                </button>
              ))}
            </div>
          </div>
        </div>

        <p className="text-xs text-slate-500 tabular-nums">
          <strong>Cohort:</strong> n = {tierData.n.toLocaleString()} children ·{" "}
          <strong>Target:</strong> <code className="text-teal-700">{tierData.target}</code> ·{" "}
          <strong>Base Rate ({mode}):</strong> {(prev * 100).toFixed(2)}%
        </p>

        <div className="overflow-x-auto">
          <table className="w-full text-sm text-left">
            <thead>
              <tr className="border-b border-slate-200 text-[11px] uppercase tracking-wider text-slate-500">
                <th className="py-2.5 pr-4">Model Family</th>
                <th className="py-2.5 px-4 text-right">ROC-AUC ↑</th>
                <th className="py-2.5 px-4 text-right">PR-AUC ↑</th>
                <th className="py-2.5 pl-4 text-right">Brier Score ↓</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100 tabular-nums">
              {modelNames.map((name) => {
                const md = modelsDict[name][mode];
                const meta = MODEL_META[name] || { label: name, color: "#64748B", badge: null };
                return (
                  <tr key={name} className="hover:bg-slate-50/70">
                    <td className="py-3 pr-4 font-medium text-slate-900 flex items-center gap-2">
                      <span className="w-2.5 h-2.5 rounded-full shrink-0" style={{ backgroundColor: meta.color }} />
                      <span>{meta.label}</span>
                      {meta.badge && (
                        <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded-full text-[10px] font-bold bg-teal-50 text-teal-800 border border-teal-200">
                          <Award className="w-3 h-3" /> {meta.badge}
                        </span>
                      )}
                    </td>
                    <td className="py-3 px-4 text-right font-semibold text-slate-900">{md.roc_auc.toFixed(4)}</td>
                    <td className="py-3 px-4 text-right text-slate-700">{md.pr_auc.toFixed(4)}</td>
                    <td className="py-3 pl-4 text-right text-slate-700">{md.brier.toFixed(4)}</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </div>

      {/* 3. Overlaid Curves */}
      <div className="rounded-2xl border border-slate-200/90 bg-white p-6 shadow-xs space-y-5">
        <div className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-100 pb-4">
          <div className="flex items-center gap-2">
            <TrendingUp className="w-4 h-4 text-teal-700" />
            <h3 className="text-base font-semibold text-slate-900">Out-of-Fold Diagnostic Curves</h3>
          </div>
          <div className="inline-flex p-1 rounded-lg bg-slate-100 border border-slate-200">
            {[
              { id: "roc", label: "ROC Curves" },
              { id: "pr", label: "Precision-Recall" },
              { id: "cal", label: "Calibration (10 Bins)" },
            ].map((t) => (
              <button
                key={t.id}
                onClick={() => setCurveTab(t.id)}
                className={`px-3 py-1.5 rounded-md text-xs font-semibold transition cursor-pointer ${
                  curveTab === t.id ? "bg-white text-teal-800 shadow-2xs" : "text-slate-600 hover:text-slate-900"
                }`}
              >
                {t.label}
              </button>
            ))}
          </div>
        </div>

        {curveTab === "roc" && (
          <CurveSVG
            title="ROC Curve Comparison (All 4 Models)"
            xLabel="False Positive Rate (1 − Specificity)"
            yLabel="True Positive Rate (Sensitivity / Recall)"
            series={rocSeries}
            diag
          />
        )}
        {curveTab === "pr" && (
          <CurveSVG
            title="Precision-Recall Curve Comparison"
            xLabel="Recall (Sensitivity)"
            yLabel="Precision (Positive Predictive Value)"
            series={prSeries}
            hLine={prev}
          />
        )}
        {curveTab === "cal" && (
          <CurveSVG
            title="Calibration Reliability Diagram (10 Bins)"
            xLabel="Mean Predicted Probability"
            yLabel="Observed Elevated Lead Rate"
            series={calSeries}
            diag
            showPoints
          />
        )}
      </div>

      {/* 4. Threshold Simulator & Confusion Matrix */}
      <div className="rounded-2xl border border-slate-200/90 bg-white p-6 shadow-xs space-y-5">
        <div className="flex items-center gap-2 border-b border-slate-100 pb-4">
          <SlidersHorizontal className="w-4 h-4 text-teal-700" />
          <h3 className="text-base font-semibold text-slate-900">Screening Threshold Simulator & Confusion Matrix</h3>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-2 gap-5 items-center">
          <label className="block text-sm">
            <span className="text-slate-700 font-medium block mb-1.5">Model to Inspect</span>
            <select
              value={thrModel}
              onChange={(e) => setThrModel(e.target.value)}
              className="w-full rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm text-slate-900"
            >
              {modelNames.map((name) => (
                <option key={name} value={name}>{MODEL_META[name]?.label || name}</option>
              ))}
            </select>
          </label>

          <label className="block text-sm">
            <div className="flex justify-between text-slate-700 mb-1.5">
              <span className="font-medium">Decision Threshold</span>
              <span className="font-bold text-teal-800 tabular-nums">{thrRow.threshold.toFixed(2)}</span>
            </div>
            <input
              type="range"
              min={0.1}
              max={0.9}
              step={0.05}
              value={threshold}
              onChange={(e) => setThreshold(Number(e.target.value))}
              className="w-full accent-teal-700 cursor-pointer"
            />
          </label>
        </div>

        <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-center">
          <div className="lg:col-span-6 grid grid-cols-2 gap-3 tabular-nums">
            <div className="rounded-xl border border-teal-200 bg-teal-50/70 p-4 text-center">
              <p className="text-[11px] font-bold uppercase text-teal-700">True Negative (TN)</p>
              <p className="text-2xl font-bold text-teal-950 mt-1">{Math.round(thrRow.tn).toLocaleString()}</p>
              <p className="text-[11px] text-teal-800/80">Correctly cleared</p>
            </div>
            <div className="rounded-xl border border-amber-200 bg-amber-50/70 p-4 text-center">
              <p className="text-[11px] font-bold uppercase text-amber-700">False Positive (FP)</p>
              <p className="text-2xl font-bold text-amber-950 mt-1">{Math.round(thrRow.fp).toLocaleString()}</p>
              <p className="text-[11px] text-amber-800/80">Extra blood test</p>
            </div>
            <div className="rounded-xl border border-rose-200 bg-rose-50/70 p-4 text-center">
              <p className="text-[11px] font-bold uppercase text-rose-700">False Negative (FN)</p>
              <p className="text-2xl font-bold text-rose-950 mt-1">{Math.round(thrRow.fn).toLocaleString()}</p>
              <p className="text-[11px] text-rose-800/80">Missed elevated case</p>
            </div>
            <div className="rounded-xl border border-sky-200 bg-sky-50/70 p-4 text-center">
              <p className="text-[11px] font-bold uppercase text-sky-700">True Positive (TP)</p>
              <p className="text-2xl font-bold text-sky-950 mt-1">{Math.round(thrRow.tp).toLocaleString()}</p>
              <p className="text-[11px] text-sky-800/80">Elevated case caught</p>
            </div>
          </div>

          <div className="lg:col-span-6 grid grid-cols-2 gap-3 tabular-nums">
            {[
              { label: "Recall (Sensitivity)", val: `${(thrRow.recall * 100).toFixed(1)}%` },
              { label: "Precision (PPV)", val: `${(thrRow.precision * 100).toFixed(1)}%` },
              { label: "Specificity", val: `${(thrRow.specificity * 100).toFixed(1)}%` },
              { label: "Children Flagged", val: `${thrRow.flagged_pct.toFixed(1)}%` },
            ].map((k) => (
              <div key={k.label} className="rounded-xl border border-slate-200 bg-slate-50/70 p-4">
                <p className="text-[11px] font-bold uppercase tracking-wider text-slate-500">{k.label}</p>
                <p className="text-2xl font-bold text-slate-900 mt-1">{k.val}</p>
              </div>
            ))}
            <p className="col-span-2 text-xs text-slate-500">
              <strong>F1 Score:</strong> {thrRow.f1.toFixed(4)} — Lowering the threshold catches more elevated
              children (higher recall) at the cost of referring more children for confirmatory blood testing.
            </p>
          </div>
        </div>
      </div>
    </div>
  );
}
