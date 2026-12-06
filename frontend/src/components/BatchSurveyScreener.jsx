import { useEffect, useMemo, useRef, useState } from "react";
import {
  Upload,
  FileSpreadsheet,
  Download,
  AlertTriangle,
  CheckCircle2,
  Search,
  Loader2,
  SlidersHorizontal,
  MapPin,
  ShieldAlert,
  Info,
  ChevronDown,
  ChevronUp,
} from "lucide-react";

const TIER_STYLES = {
  Low: { badge: "bg-emerald-50 text-emerald-800 border-emerald-200", bar: "bg-emerald-600" },
  Moderate: { badge: "bg-sky-50 text-sky-800 border-sky-200", bar: "bg-sky-600" },
  High: { badge: "bg-amber-50 text-amber-800 border-amber-200", bar: "bg-amber-500" },
  "Very High": { badge: "bg-rose-50 text-rose-800 border-rose-200", bar: "bg-rose-700" },
};

const SCHEMA_FIELDS = [
  { col: "child_id", req: "Optional", spec: "Unique record ID (auto-assigned if blank)" },
  { col: "division_code, district_code", req: "Required", spec: "MICS 2025 code or Bangladesh name (67 units)" },
  { col: "area_type, child_sex", req: "Required", spec: "Urban|Rural · Male|Female" },
  { col: "child_age_months", req: "Required", spec: "Numeric 12–59 months" },
  { col: "mother_education_ord", req: "Required", spec: "Ordinal 0 (None) to 5 (Higher)" },
  { col: "sleeping_rooms_capped", req: "Required", spec: "Ordinal 1 to 4+" },
  { col: "pica_freq_ord, contact_surma_ord", req: "Required", spec: "Ordinal 1 (Never) to 4 (Frequent)" },
  { col: "floor_group", req: "Required", spec: "Natural_Earth_Dung | Finished_Cement | Finished_Tiles_Other | Rudimentary_Other" },
  { col: "wall_group", req: "Required", spec: "Natural_Mud_Bamboo | Tin | Bricks | Cement_Concrete | Other_Wood" },
  { col: "interior_paint", req: "Required", spec: "No_Paint | Good_Paint | Peeling_Paint" },
  { col: "water_source_group", req: "Required", spec: "Tubewell_Shallow | Tubewell_Deep | Piped_Dwelling_Yard | Piped_Shared_Public | Other_Water_Source" },
  { col: "nearby_* & contact_* (6 flags)", req: "Default 0", spec: "Binary 0/1: battery, ewaste, auto_jewelry, high_risk_job, unsure flags" },
];

function csvEscape(val) {
  const s = String(val ?? "");
  return /[",\n]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s;
}

export default function BatchSurveyScreener() {
  const fileRef = useRef(null);
  const [models, setModels] = useState([]);
  const [modelId, setModelId] = useState("logistic_regression");
  const [threshold, setThreshold] = useState(0.4);
  const [fileName, setFileName] = useState(null);
  const [fileFormat, setFileFormat] = useState("csv");
  const [rawContent, setRawContent] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);
  const [result, setResult] = useState(null);
  const [tierFilter, setTierFilter] = useState("ALL");
  const [search, setSearch] = useState("");
  const [dragOver, setDragOver] = useState(false);
  const [showSchema, setShowSchema] = useState(false);

  useEffect(() => {
    fetch("/api/v1/models")
      .then((r) => r.json())
      .then((d) => {
        setModels(d.models || []);
        if (d.default_model_id) setModelId(d.default_model_id);
      })
      .catch(() => {});
  }, []);

  const scoreBatch = async (contentStr, fmt, selectedModel = modelId, thr = threshold) => {
    if (!contentStr) return;
    setLoading(true);
    setError(null);
    try {
      const res = await fetch("/api/v1/batch-predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          model_id: selectedModel,
          threshold: thr,
          format: fmt,
          content: contentStr,
        }),
      });
      const body = await res.json();
      if (!res.ok) throw new Error(body.detail || `HTTP ${res.status}`);
      setResult(body);
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  };

  const handleFile = (file) => {
    if (!file) return;
    const isJson = file.name.toLowerCase().endsWith(".json");
    const fmt = isJson ? "json" : "csv";
    const reader = new FileReader();
    reader.onload = (e) => {
      const text = String(e.target?.result || "");
      setFileName(file.name);
      setFileFormat(fmt);
      setRawContent(text);
      scoreBatch(text, fmt, modelId, threshold);
    };
    reader.readAsText(file);
  };

  const handleModelSwitch = (nextModel) => {
    setModelId(nextModel);
    if (rawContent) {
      scoreBatch(rawContent, fileFormat, nextModel, threshold);
    }
  };

  const liveStats = useMemo(() => {
    if (!result) return null;
    const rows = result.results.map((r) => ({
      ...r,
      liveFlagged: r.probability >= threshold,
    }));
    const flaggedCount = rows.filter((r) => r.liveFlagged).length;
    const flaggedPct = rows.length ? (flaggedCount / rows.length) * 100 : 0;

    const distMap = {};
    for (const r of rows) {
      const key = `${r.district_name}__${r.division_name}`;
      if (!distMap[key]) {
        distMap[key] = {
          district_name: r.district_name,
          division_name: r.division_name,
          n: 0,
          sumPct: 0,
          hv: 0,
          flagged: 0,
        };
      }
      distMap[key].n += 1;
      distMap[key].sumPct += r.probability_pct;
      if (r.tier === "High" || r.tier === "Very High") distMap[key].hv += 1;
      if (r.liveFlagged) distMap[key].flagged += 1;
    }
    const districts = Object.values(distMap)
      .map((d) => ({
        ...d,
        mean_risk_pct: Number((d.sumPct / d.n).toFixed(1)),
      }))
      .sort((a, b) => b.mean_risk_pct - a.mean_risk_pct);

    return { rows, flaggedCount, flaggedPct, districts };
  }, [result, threshold]);

  const filteredRows = useMemo(() => {
    if (!liveStats) return [];
    let list = liveStats.rows;
    if (tierFilter === "FLAGGED") {
      list = list.filter((r) => r.liveFlagged);
    } else if (tierFilter !== "ALL") {
      list = list.filter((r) => r.tier === tierFilter);
    }
    if (search.trim()) {
      const q = search.trim().toLowerCase();
      list = list.filter(
        (r) =>
          r.child_id.toLowerCase().includes(q) ||
          r.district_name.toLowerCase().includes(q) ||
          r.division_name.toLowerCase().includes(q) ||
          r.top_driver.toLowerCase().includes(q)
      );
    }
    return [...list].sort((a, b) => b.probability - a.probability);
  }, [liveStats, tierFilter, search]);

  const handleExportCSV = () => {
    if (!liveStats) return;
    const headers = [
      "row_number",
      "child_id",
      "division_name",
      "district_name",
      "area_type",
      "child_age_months",
      "child_sex",
      "risk_probability_pct",
      "risk_tier",
      `flagged_at_tau_${threshold.toFixed(2)}`,
      "primary_risk_driver",
      "recommended_action",
    ];
    const lines = [
      headers.join(","),
      ...liveStats.rows.map((r) =>
        [
          r.row_number,
          r.child_id,
          r.division_name,
          r.district_name,
          r.area_type,
          r.child_age_months,
          r.child_sex,
          r.probability_pct,
          r.tier,
          r.liveFlagged ? "YES" : "NO",
          r.top_driver,
          r.recommended_action,
        ]
          .map(csvEscape)
          .join(",")
      ),
    ];
    const blob = new Blob([lines.join("\n")], { type: "text/csv;charset=utf-8;" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `leadsight_scored_${modelId}.csv`;
    a.click();
    URL.revokeObjectURL(url);
  };

  return (
    <div className="space-y-5">
      {/* Research Cohort Ingestion Card */}
      <div className="rounded-2xl border border-slate-200/90 bg-white p-6 shadow-sm space-y-5">
        <div className="flex flex-wrap items-start justify-between gap-3 border-b border-slate-100 pb-4">
          <div>
            <h2 className="text-base font-bold text-slate-900 flex items-center gap-2">
              <FileSpreadsheet className="w-4 h-4 text-teal-700" />
              Cohort Survey Ingestion &amp; Risk Stratification
            </h2>
            <p className="text-xs text-slate-500 mt-0.5">
              Upload a structured field survey dataset (.CSV or .JSON, up to 5,000 children aged 12–59 months) for vectorized scoring and referral triage.
            </p>
          </div>

          <button
            type="button"
            onClick={() => setShowSchema((s) => !s)}
            className="px-3 py-1.5 rounded-lg border border-slate-200 bg-slate-50 hover:bg-slate-100 text-xs font-semibold text-slate-700 inline-flex items-center gap-1.5 cursor-pointer transition"
          >
            <Info className="w-3.5 h-3.5 text-teal-700" />
            Input Schema
            {showSchema ? <ChevronUp className="w-3.5 h-3.5" /> : <ChevronDown className="w-3.5 h-3.5" />}
          </button>
        </div>

        {showSchema && (
          <div className="rounded-xl border border-slate-200 bg-slate-50/90 p-4 space-y-2.5">
            <p className="text-[11px] font-bold uppercase tracking-wider text-slate-600">
              Validated 15-Feature MICS 2025 Survey Contract
            </p>
            <div className="grid grid-cols-1 md:grid-cols-2 gap-x-6 gap-y-1.5 text-[11px]">
              {SCHEMA_FIELDS.map((f) => (
                <div key={f.col} className="flex items-start justify-between gap-2 border-b border-slate-200/70 pb-1">
                  <code className="text-teal-800 font-semibold shrink-0">{f.col}</code>
                  <span className="text-slate-600 text-right">{f.spec}</span>
                </div>
              ))}
            </div>
          </div>
        )}

        <div className="grid grid-cols-1 lg:grid-cols-12 gap-5 items-center">
          {/* Clean Institutional Dropzone */}
          <div
            onDragOver={(e) => {
              e.preventDefault();
              setDragOver(true);
            }}
            onDragLeave={() => setDragOver(false)}
            onDrop={(e) => {
              e.preventDefault();
              setDragOver(false);
              handleFile(e.dataTransfer.files?.[0]);
            }}
            onClick={() => fileRef.current?.click()}
            className={`lg:col-span-6 rounded-xl border-2 border-dashed px-6 py-7 text-center cursor-pointer transition ${
              dragOver
                ? "border-teal-600 bg-teal-50/70"
                : fileName
                  ? "border-teal-500/60 bg-teal-50/25 hover:border-teal-600"
                  : "border-slate-300 bg-slate-50/70 hover:border-teal-600 hover:bg-slate-50"
            }`}
          >
            <input
              ref={fileRef}
              type="file"
              accept=".csv,.json,text/csv,application/json"
              onChange={(e) => handleFile(e.target.files?.[0])}
              className="hidden"
            />
            {loading ? (
              <Loader2 className="w-7 h-7 text-teal-700 mx-auto mb-2 animate-spin" />
            ) : (
              <div className="w-10 h-10 rounded-xl bg-teal-50 border border-teal-200/80 text-teal-700 flex items-center justify-center mx-auto mb-2.5">
                <Upload className="w-5 h-5" />
              </div>
            )}
            <p className="text-sm font-semibold text-slate-900">
              {fileName ? fileName : "Drop survey dataset (.CSV or .JSON) or click to select"}
            </p>
            <p className="text-[11px] text-slate-500 mt-1">
              Automatic MICS district resolution · Strict Pydantic schema validation · Row-level error isolation
            </p>
          </div>

          {/* Model + Live Triage Threshold Controls */}
          <div className="lg:col-span-6 space-y-4">
            <div>
              <label className="block text-[10px] font-bold uppercase tracking-wider text-slate-500 mb-1.5">
                Inference Model Family
              </label>
              <select
                value={modelId}
                onChange={(e) => handleModelSwitch(e.target.value)}
                className="w-full rounded-xl border border-slate-300 bg-white px-3.5 py-2.5 text-xs font-semibold text-slate-900 focus:border-teal-600 focus:outline-none shadow-2xs"
              >
                {models.length > 0 ? (
                  models.map((m) => (
                    <option key={m.id} value={m.id}>
                      {m.name}{" "}
                      {m.recommended
                        ? `(Production · AUC ${m.roc_auc_weighted.toFixed(4)})`
                        : `(AUC ${m.roc_auc_weighted.toFixed(4)})`}
                    </option>
                  ))
                ) : (
                  <option value="logistic_regression">Logistic Regression (Production)</option>
                )}
              </select>
            </div>

            <div className="rounded-xl border border-slate-200/80 bg-slate-50/70 p-3.5 space-y-2">
              <div className="flex items-center justify-between text-xs">
                <span className="font-semibold text-slate-700 flex items-center gap-1.5">
                  <SlidersHorizontal className="w-3.5 h-3.5 text-teal-700" />
                  Referral Decision Threshold (τ)
                </span>
                <span className="font-mono font-bold text-teal-800 bg-white border border-teal-200 px-2.5 py-0.5 rounded-md tabular-nums">
                  τ = {threshold.toFixed(2)}
                </span>
              </div>
              <input
                type="range"
                min={0.1}
                max={0.9}
                step={0.05}
                value={threshold}
                onChange={(e) => setThreshold(Number(e.target.value))}
                className="w-full cursor-pointer"
              />
              <p className="text-[10.5px] text-slate-500">
                Anchored at 0.40 (~38.5% national prevalence). Adjust live to match clinic blood-testing capacity.
              </p>
            </div>
          </div>
        </div>

        {error && (
          <div className="rounded-xl border border-rose-200 bg-rose-50 px-4 py-3 text-xs text-rose-800 flex items-center gap-2">
            <AlertTriangle className="w-4 h-4 shrink-0" />
            <span>{error}</span>
          </div>
        )}
      </div>

      {/* Results Dashboard */}
      {result && liveStats && (
        <>
          {/* Executive KPI Strip */}
          <div className="grid grid-cols-2 lg:grid-cols-4 gap-3.5">
            {[
              {
                label: "Records Validated",
                val: `${result.valid_rows.toLocaleString()} / ${result.total_rows.toLocaleString()}`,
                sub: result.invalid_rows > 0 ? `${result.invalid_rows} row(s) isolated` : "100% schema compliant",
                accent: "border-t-teal-700",
              },
              {
                label: "Cohort Mean Risk",
                val: `${result.mean_probability_pct.toFixed(1)}%`,
                sub: `Median ${result.median_probability_pct.toFixed(1)}% · National ${result.national_weighted_avg_pct.toFixed(1)}%`,
                accent: "border-t-slate-700",
              },
              {
                label: "High / Very High Tier",
                val: `${result.high_very_high_count} (${result.high_very_high_pct.toFixed(1)}%)`,
                sub: "Priority pediatric BLL referral",
                accent: "border-t-rose-600",
              },
              {
                label: `Flagged at τ = ${threshold.toFixed(2)}`,
                val: `${liveStats.flaggedCount} (${liveStats.flaggedPct.toFixed(1)}%)`,
                sub: result.model_name,
                accent: "border-t-amber-500",
              },
            ].map((k) => (
              <div
                key={k.label}
                className={`rounded-xl border border-slate-200/90 border-t-[3px] ${k.accent} bg-white px-4 py-3.5 shadow-sm`}
              >
                <p className="text-[10px] font-bold uppercase tracking-wider text-slate-500">{k.label}</p>
                <p className="text-xl font-extrabold text-slate-900 mt-1 tabular-nums">{k.val}</p>
                <p className="text-[11px] text-slate-500 mt-0.5 truncate">{k.sub}</p>
              </div>
            ))}
          </div>

          {result.errors.length > 0 && (
            <div className="rounded-xl border border-amber-200 bg-amber-50/90 p-4 space-y-2">
              <p className="text-xs font-bold text-amber-900 flex items-center gap-1.5">
                <AlertTriangle className="w-4 h-4 text-amber-700" />
                {result.errors.length} Row(s) Isolated Due to Schema / Range Violations
              </p>
              <div className="max-h-32 overflow-y-auto space-y-1 text-[11px] font-mono text-amber-950">
                {result.errors.map((e) => (
                  <div key={`${e.row_number}-${e.child_id}`}>
                    Row {e.row_number} ({e.child_id}): {e.error}
                  </div>
                ))}
              </div>
            </div>
          )}

          {/* Cohort Analytics Row */}
          <div className="grid grid-cols-1 lg:grid-cols-12 gap-5">
            <div className="lg:col-span-6 rounded-2xl border border-slate-200/90 bg-white p-5 shadow-sm space-y-5">
              <div className="space-y-3">
                <h3 className="text-sm font-bold text-slate-900 flex items-center gap-1.5">
                  <ShieldAlert className="w-4 h-4 text-rose-700" />
                  Cohort Risk-Tier Stratification
                </h3>
                <div className="h-3.5 rounded-full bg-slate-100 overflow-hidden flex">
                  {result.tier_counts.map((t) =>
                    t.pct > 0 ? (
                      <div
                        key={t.tier}
                        className={`${TIER_STYLES[t.tier].bar} h-full transition-all`}
                        style={{ width: `${t.pct}%` }}
                        title={`${t.tier}: ${t.count} (${t.pct}%)`}
                      />
                    ) : null
                  )}
                </div>
                <div className="grid grid-cols-4 gap-2 text-center tabular-nums">
                  {result.tier_counts.map((t) => (
                    <div key={t.tier} className={`rounded-xl border px-2 py-2 ${TIER_STYLES[t.tier].badge}`}>
                      <p className="text-[10px] font-bold uppercase">{t.tier}</p>
                      <p className="text-base font-extrabold mt-0.5">{t.count}</p>
                      <p className="text-[10px] opacity-80">{t.pct.toFixed(1)}%</p>
                    </div>
                  ))}
                </div>
              </div>

              <div className="pt-3.5 border-t border-slate-100 space-y-2.5">
                <h3 className="text-[11px] font-bold uppercase tracking-wider text-slate-500">
                  Reported Modifiable Exposures in Cohort
                </h3>
                {result.factor_prevalence.map((f) => (
                  <div key={f.factor} className="space-y-1">
                    <div className="flex justify-between text-xs tabular-nums">
                      <span className="font-medium text-slate-800">{f.factor}</span>
                      <span className="font-mono text-slate-600">
                        {f.exposed_count}/{result.valid_rows} (<strong>{f.exposed_pct.toFixed(1)}%</strong>)
                      </span>
                    </div>
                    <div className="h-1.5 rounded-full bg-slate-100 overflow-hidden">
                      <div
                        className="h-full rounded-full bg-teal-600"
                        style={{ width: `${Math.min(100, f.exposed_pct)}%` }}
                      />
                    </div>
                  </div>
                ))}
              </div>
            </div>

            <div className="lg:col-span-6 rounded-2xl border border-slate-200/90 bg-white p-5 shadow-sm space-y-3">
              <div className="flex items-center justify-between border-b border-slate-100 pb-3">
                <h3 className="text-sm font-bold text-slate-900 flex items-center gap-1.5">
                  <MapPin className="w-4 h-4 text-rose-700" />
                  Geographic Concentration ({liveStats.districts.length} Districts)
                </h3>
              </div>

              <div className="overflow-x-auto max-h-[300px] overflow-y-auto">
                <table className="w-full text-xs text-left">
                  <thead className="sticky top-0 bg-white">
                    <tr className="border-b border-slate-200 text-[10px] uppercase tracking-wider text-slate-500">
                      <th className="py-2 pr-2">District / City Corp</th>
                      <th className="py-2 px-2 text-right">n</th>
                      <th className="py-2 px-2 text-right">Mean Risk</th>
                      <th className="py-2 px-2 text-right">High/V.High</th>
                      <th className="py-2 pl-2 text-right">Flagged</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100 tabular-nums">
                    {liveStats.districts.map((d) => (
                      <tr key={`${d.district_name}-${d.division_name}`} className="hover:bg-slate-50/90">
                        <td className="py-2.5 pr-2">
                          <span className="font-semibold text-slate-900">{d.district_name}</span>
                          <span className="text-[10px] text-slate-400 ml-1.5">{d.division_name}</span>
                        </td>
                        <td className="py-2.5 px-2 text-right text-slate-700">{d.n}</td>
                        <td className="py-2.5 px-2 text-right font-mono font-bold text-slate-900">
                          {d.mean_risk_pct.toFixed(1)}%
                        </td>
                        <td className="py-2.5 px-2 text-right text-rose-700 font-semibold">{d.hv}</td>
                        <td className="py-2.5 pl-2 text-right font-mono font-semibold text-teal-800">{d.flagged}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          </div>

          {/* Individual Triage Table + Export */}
          <div className="rounded-2xl border border-slate-200/90 bg-white p-5 shadow-sm space-y-4">
            <div className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-100 pb-3.5">
              <div>
                <h3 className="text-sm font-bold text-slate-900">
                  Prioritized Field Triage Roster ({filteredRows.length} records)
                </h3>
                <p className="text-[11px] text-slate-500">
                  Ranked by estimated probability of BLL ≥ 5 µg/dL · Confirm elevated cases via laboratory venous testing.
                </p>
              </div>
              <button
                type="button"
                onClick={handleExportCSV}
                className="px-4 py-2 rounded-lg bg-[#0B1924] hover:bg-slate-800 text-white text-xs font-semibold inline-flex items-center gap-1.5 cursor-pointer shadow-xs transition"
              >
                <Download className="w-3.5 h-3.5" /> Export Scored CSV
              </button>
            </div>

            <div className="flex flex-wrap items-center justify-between gap-3">
              <div className="relative flex-1 min-w-[220px]">
                <Search className="w-3.5 h-3.5 text-slate-400 absolute left-3 top-1/2 -translate-y-1/2" />
                <input
                  type="text"
                  value={search}
                  onChange={(e) => setSearch(e.target.value)}
                  placeholder="Filter by Child ID, district, division, or risk driver..."
                  className="w-full rounded-lg border border-slate-300 bg-white pl-8 pr-3 py-1.5 text-xs text-slate-900 focus:border-teal-600 focus:outline-none"
                />
              </div>

              <div className="inline-flex flex-wrap p-0.5 rounded-lg bg-slate-100 border border-slate-200 text-[11px] font-semibold">
                {["ALL", "FLAGGED", "Very High", "High", "Moderate", "Low"].map((t) => (
                  <button
                    key={t}
                    type="button"
                    onClick={() => setTierFilter(t)}
                    className={`px-2.5 py-1 rounded-md transition cursor-pointer ${
                      tierFilter === t ? "bg-white text-teal-800 shadow-2xs" : "text-slate-600"
                    }`}
                  >
                    {t === "FLAGGED" ? `Flagged (≥${threshold.toFixed(2)})` : t}
                  </button>
                ))}
              </div>
            </div>

            <div className="overflow-x-auto max-h-[420px] overflow-y-auto">
              <table className="w-full text-xs text-left">
                <thead className="sticky top-0 bg-white z-10">
                  <tr className="border-b border-slate-200 text-[10px] uppercase tracking-wider text-slate-500">
                    <th className="py-2 pr-3">Child ID</th>
                    <th className="py-2 px-2">Location</th>
                    <th className="py-2 px-2">Age / Sex</th>
                    <th className="py-2 px-2 text-right">Risk %</th>
                    <th className="py-2 px-2">Tier</th>
                    <th className="py-2 px-2 text-center">Referral</th>
                    <th className="py-2 px-2">Primary Driver</th>
                    <th className="py-2 pl-2">Recommended Action</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100 tabular-nums">
                  {filteredRows.map((r) => (
                    <tr key={`${r.row_number}-${r.child_id}`} className="hover:bg-slate-50/80">
                      <td className="py-2.5 pr-3 font-mono font-semibold text-slate-900">{r.child_id}</td>
                      <td className="py-2.5 px-2">
                        <span className="font-medium text-slate-800">{r.district_name}</span>
                        <span className="text-[10px] text-slate-400 block">{r.division_name} · {r.area_type}</span>
                      </td>
                      <td className="py-2.5 px-2 text-slate-700 whitespace-nowrap">
                        {r.child_age_months}m · {r.child_sex[0]}
                      </td>
                      <td className="py-2.5 px-2 text-right font-mono font-bold text-slate-900">
                        {r.probability_pct.toFixed(1)}%
                      </td>
                      <td className="py-2.5 px-2">
                        <span className={`px-2 py-0.5 rounded-full border text-[10px] font-bold whitespace-nowrap ${TIER_STYLES[r.tier].badge}`}>
                          {r.tier}
                        </span>
                      </td>
                      <td className="py-2.5 px-2 text-center">
                        {r.liveFlagged ? (
                          <span className="inline-flex items-center px-1.5 py-0.5 rounded bg-rose-100 text-rose-800 text-[10px] font-bold">
                            FLAGGED
                          </span>
                        ) : (
                          <span className="text-slate-400 text-[10px]">—</span>
                        )}
                      </td>
                      <td className="py-2.5 px-2 font-mono text-[11px] text-slate-700">{r.top_driver}</td>
                      <td className="py-2.5 pl-2 text-slate-600">{r.recommended_action}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        </>
      )}

      {!result && !loading && (
        <div className="rounded-xl border border-slate-200/80 bg-white/80 px-5 py-4 text-xs text-slate-600 flex items-center gap-2.5">
          <CheckCircle2 className="w-4 h-4 text-teal-700 shrink-0" />
          <span>
            Drop a field survey <code className="text-teal-800 font-semibold">.csv</code> or{" "}
            <code className="text-teal-800 font-semibold">.json</code> dataset above to generate instant cohort stratification, geographic concentration metrics, and an exportable triage roster.
          </span>
        </div>
      )}
    </div>
  );
}
