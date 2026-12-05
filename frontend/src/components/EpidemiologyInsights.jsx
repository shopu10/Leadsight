import { useEffect, useMemo, useState } from "react";
import {
  Loader2,
  MapPin,
  Search,
  BarChart3,
  Layers,
  ShieldAlert,
  RotateCcw,
} from "lucide-react";

const DIVISION_SHAPES = {
  "55": {
    pts: "41,14 68,26 105,36 138,56 134,92 122,119 75,119 42,102 22,74 20,52",
    lx: 82,
    ly: 74,
  },
  "50": {
    pts: "42,102 75,119 122,119 132,148 130,188 92,196 58,186 24,166 28,132",
    lx: 80,
    ly: 152,
  },
  "45": {
    pts: "134,92 178,100 222,110 214,148 178,162 132,148 122,119",
    lx: 174,
    ly: 128,
  },
  "60": {
    pts: "222,110 278,112 316,120 310,162 288,196 254,204 220,184 214,148",
    lx: 266,
    ly: 158,
  },
  "30": {
    pts: "132,148 178,162 214,148 220,184 210,224 196,262 162,276 132,270 116,240 104,208 130,188",
    lx: 150,
    ly: 244,
  },
  "40": {
    pts: "58,186 92,196 130,188 104,208 116,240 132,270 134,312 126,350 94,358 64,344 58,302 52,256 44,218",
    lx: 88,
    ly: 274,
  },
  "10": {
    pts: "132,270 162,276 196,262 204,308 194,352 162,360 126,350 134,312",
    lx: 166,
    ly: 314,
  },
  "20": {
    pts: "254,204 220,184 210,224 196,262 204,308 232,306 254,334 268,378 282,424 294,442 308,434 328,378 334,322 316,272 288,256 266,264 256,232",
    lx: 290,
    ly: 304,
  },
};

const HOTSPOT_PINS = [
  { match: "Dhaka North", short: "DNCC", x: 174, y: 194 },
  { match: "Dhaka South", short: "DSCC", x: 169, y: 211 },
  { match: "Narayanganj", short: "Narayanganj", x: 189, y: 219 },
  { match: "Chattogram City", short: "Ctg CC", x: 263, y: 326 },
];

function prevalenceColor(pct) {
  if (pct >= 80) return "#881337";
  if (pct >= 60) return "#BE123C";
  if (pct >= 45) return "#E11D48";
  if (pct >= 35) return "#F97316";
  if (pct >= 25) return "#F59E0B";
  if (pct >= 15) return "#38BDF8";
  return "#0F766E";
}

function prevalenceTextColor(pct) {
  return pct >= 35 || pct < 15 ? "#FFFFFF" : "#0F172A";
}

export default function EpidemiologyInsights() {
  const [data, setData] = useState(null);
  const [error, setError] = useState(null);
  const [selectedDiv, setSelectedDiv] = useState(null);
  const [hoveredGeo, setHoveredGeo] = useState(null);
  const [distFilter, setDistFilter] = useState("top");
  const [search, setSearch] = useState("");
  const [includeGeoImp, setIncludeGeoImp] = useState(false);

  useEffect(() => {
    fetch("/api/v1/insights")
      .then((r) => {
        if (!r.ok) throw new Error(`Insights API HTTP ${r.status}`);
        return r.json();
      })
      .then(setData)
      .catch((err) => setError(err.message));
  }, []);

  const divByCode = useMemo(() => {
    if (!data) return {};
    return Object.fromEntries(data.divisions.map((d) => [d.code, d]));
  }, [data]);

  const hotspotData = useMemo(() => {
    if (!data) return [];
    return HOTSPOT_PINS.map((pin) => {
      const dist = data.districts.find((d) =>
        d.name.toLowerCase().includes(pin.match.toLowerCase())
      );
      return dist ? { ...pin, dist } : null;
    }).filter(Boolean);
  }, [data]);

  const filteredDistricts = useMemo(() => {
    if (!data) return [];
    let list = data.districts;
    if (selectedDiv) {
      list = list.filter((d) => d.division_code === selectedDiv);
    }
    if (search.trim()) {
      const q = search.trim().toLowerCase();
      list = list.filter(
        (d) =>
          d.name.toLowerCase().includes(q) || d.division_name.toLowerCase().includes(q)
      );
    }
    if (!selectedDiv && !search.trim()) {
      if (distFilter === "top") return list.slice(0, 15);
      if (distFilter === "bottom") return [...list.slice(-15)].reverse();
    }
    return list;
  }, [data, selectedDiv, search, distFilter]);

  if (error) {
    return (
      <div className="rounded-2xl border border-rose-200 bg-rose-50 p-6 text-sm text-rose-800">
        Failed to load epidemiology insights: {error}
      </div>
    );
  }

  if (!data) {
    return (
      <div className="flex items-center justify-center gap-2 py-16 text-slate-500">
        <Loader2 className="w-5 h-5 animate-spin text-teal-700" /> Loading Bangladesh spatial exposure map & feature impact...
      </div>
    );
  }

  const nat = data.national;
  const activeImp = includeGeoImp
    ? data.global_feature_importance
    : data.global_feature_importance.filter((r) => !r.is_geographic);
  const maxImpSD = Math.max(0.1, ...activeImp.map((r) => r.log_odds_sd));

  const topORs = data.odds_ratios.slice(0, 16);
  const maxAbsOR = Math.max(0.25, ...topORs.map((o) => Math.abs(o.log_odds)));

  const maxTierPct = Math.max(85, ...data.risk_tiers.map((t) => t.observed_weighted_pct));

  return (
    <div className="space-y-5">
      {/* KPI Headline Strip */}
      <div className="grid grid-cols-2 lg:grid-cols-4 gap-3">
        {[
          {
            label: "National Burden (≥5 µg/dL)",
            val: `${nat.weighted_pct_5.toFixed(1)}%`,
            sub: `${nat.elevated_n.toLocaleString()} / ${nat.n_children.toLocaleString()} children · Median ${nat.median_bll} µg/dL`,
          },
          {
            label: "Geographic Disparity Ratio",
            val: `${nat.geographic_ratio}×`,
            sub: `${nat.max_district.name} (${nat.max_district.weighted_pct}%) vs. ${nat.min_district.name} (${nat.min_district.weighted_pct}%)`,
          },
          {
            label: "CDC 3.5 µg/dL Sensitivity",
            val: `${nat.weighted_pct_3_5.toFixed(1)}%`,
            sub: "Survey-weighted share above 3.5 µg/dL",
          },
          {
            label: "Geographic Units Mapped",
            val: "8 Div · 67 Units",
            sub: "64 districts + 3 City Corporations (MICS 2025)",
          },
        ].map((k) => (
          <div key={k.label} className="rounded-xl border border-slate-200/90 bg-white px-4 py-3 shadow-xs">
            <p className="text-[10px] font-bold uppercase tracking-wider text-slate-500">{k.label}</p>
            <p className="text-xl font-bold text-slate-900 mt-0.5 tabular-nums">{k.val}</p>
            <p className="text-[11px] text-slate-500 mt-0.5 truncate">{k.sub}</p>
          </div>
        ))}
      </div>

      {/* VISUAL 1: BANGLADESH CHOROPLETH MAP + 67-DISTRICT SEVERITY EXPLORER */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-5">
        {/* Left: Interactive Bangladesh Exposure Map */}
        <div className="lg:col-span-6 rounded-2xl border border-slate-200/90 bg-white p-5 shadow-xs space-y-3">
          <div className="flex items-start justify-between gap-2 border-b border-slate-100 pb-3">
            <div>
              <h2 className="text-sm font-bold text-slate-900 flex items-center gap-1.5">
                <MapPin className="w-4 h-4 text-rose-700" />
                Bangladesh Childhood Lead Exposure Map (MICS 2025)
              </h2>
              <p className="text-[11px] text-slate-500 mt-0.5">
                Deeper red = higher survey-weighted prevalence (≥ 5 µg/dL). Click a division to filter districts.
              </p>
            </div>
            {selectedDiv && (
              <button
                type="button"
                onClick={() => setSelectedDiv(null)}
                className="px-2.5 py-1 rounded-lg border border-slate-200 bg-slate-50 hover:bg-slate-100 text-[11px] font-semibold text-slate-700 flex items-center gap-1 cursor-pointer shrink-0"
              >
                <RotateCcw className="w-3 h-3" /> All 8
              </button>
            )}
          </div>

          <div className="grid grid-cols-1 sm:grid-cols-12 gap-3 items-center">
            <div className="sm:col-span-8">
              <svg
                viewBox="0 0 355 455"
                className="w-full max-w-[330px] mx-auto h-auto rounded-xl border border-slate-100 bg-sky-50/35 select-none"
              >
                {/* Bay of Bengal label */}
                <text x="155" y="418" textAnchor="middle" fontSize="9.5" fontStyle="italic" fill="#64748B" opacity="0.7">
                  Bay of Bengal
                </text>

                {/* 8 Division Polygons */}
                {Object.entries(DIVISION_SHAPES).map(([code, shape]) => {
                  const info = divByCode[code];
                  if (!info) return null;
                  const fill = prevalenceColor(info.weighted_pct);
                  const txtColor = prevalenceTextColor(info.weighted_pct);
                  const isSel = selectedDiv === code;
                  const dimmed = selectedDiv && !isSel;

                  return (
                    <g
                      key={code}
                      onClick={() => setSelectedDiv(isSel ? null : code)}
                      onMouseEnter={() =>
                        setHoveredGeo({
                          title: `${info.name} Division`,
                          pct: info.weighted_pct,
                          pct35: info.weighted_pct_3_5,
                          median: info.median_bll,
                          n: info.n,
                          elevated: info.elevated_n,
                          tag: "Division Aggregate",
                        })
                      }
                      onMouseLeave={() => setHoveredGeo(null)}
                      className="cursor-pointer transition-opacity"
                      style={{ opacity: dimmed ? 0.35 : 1 }}
                    >
                      <polygon
                        points={shape.pts}
                        fill={fill}
                        stroke={isSel ? "#0F172A" : "#FFFFFF"}
                        strokeWidth={isSel ? "2.6" : "1.5"}
                        strokeLinejoin="round"
                      />
                      <text
                        x={shape.lx}
                        y={shape.ly - 4}
                        textAnchor="middle"
                        fontSize="9.5"
                        fontWeight="700"
                        fill={txtColor}
                        style={{ pointerEvents: "none" }}
                      >
                        {info.name}
                      </text>
                      <text
                        x={shape.lx}
                        y={shape.ly + 8}
                        textAnchor="middle"
                        fontSize="9"
                        fontFamily="monospace"
                        fontWeight="700"
                        fill={txtColor}
                        style={{ pointerEvents: "none" }}
                      >
                        {info.weighted_pct.toFixed(1)}%
                      </text>
                    </g>
                  );
                })}

                {/* City Corp & Industrial Belt Hotspot Markers */}
                {hotspotData.map((h) => (
                  <g
                    key={h.short}
                    onClick={(e) => {
                      e.stopPropagation();
                      setSelectedDiv(h.dist.division_code);
                    }}
                    onMouseEnter={() =>
                      setHoveredGeo({
                        title: h.dist.name,
                        pct: h.dist.weighted_pct,
                        pct35: h.dist.weighted_pct_3_5,
                        median: h.dist.median_bll,
                        n: h.dist.n,
                        elevated: h.dist.elevated_n,
                        tag: "Industrial / Metro Hotspot",
                      })
                    }
                    onMouseLeave={() => setHoveredGeo(null)}
                    className="cursor-pointer"
                  >
                    <circle cx={h.x} cy={h.y} r="9" fill="#881337" fillOpacity="0.28" />
                    <circle
                      cx={h.x}
                      cy={h.y}
                      r="4.5"
                      fill={prevalenceColor(h.dist.weighted_pct)}
                      stroke="#FFFFFF"
                      strokeWidth="1.6"
                    />
                  </g>
                ))}
              </svg>
            </div>

            {/* Right Sidebar inside Map Card: Live Hover HUD + Legend + Hotspots */}
            <div className="sm:col-span-4 space-y-3">
              {/* Live Inspector Box */}
              <div className="rounded-xl border border-slate-200 bg-slate-50/90 p-3 min-h-[126px] flex flex-col justify-between">
                {hoveredGeo ? (
                  <>
                    <div>
                      <span className="text-[9px] font-bold uppercase tracking-wider text-rose-700">
                        {hoveredGeo.tag}
                      </span>
                      <p className="text-xs font-bold text-slate-900 leading-tight mt-0.5">
                        {hoveredGeo.title}
                      </p>
                    </div>
                    <div className="mt-2 space-y-1 text-[11px] tabular-nums">
                      <div className="flex justify-between">
                        <span className="text-slate-500">≥5 µg/dL:</span>
                        <span className="font-mono font-bold text-rose-800">{hoveredGeo.pct.toFixed(1)}%</span>
                      </div>
                      <div className="flex justify-between">
                        <span className="text-slate-500">≥3.5 µg/dL:</span>
                        <span className="font-mono font-semibold text-slate-800">{hoveredGeo.pct35.toFixed(1)}%</span>
                      </div>
                      <div className="flex justify-between">
                        <span className="text-slate-500">Median BLL:</span>
                        <span className="font-mono font-semibold text-slate-800">{hoveredGeo.median} µg/dL</span>
                      </div>
                      <div className="flex justify-between">
                        <span className="text-slate-500">Sample:</span>
                        <span className="font-mono text-slate-700">{hoveredGeo.elevated}/{hoveredGeo.n}</span>
                      </div>
                    </div>
                  </>
                ) : (
                  <div className="text-xs text-slate-500 my-auto text-center leading-relaxed">
                    Hover any <strong>division</strong> or pulsing <strong>hotspot pin</strong> to inspect exact blood-lead rates.
                  </div>
                )}
              </div>

              {/* Heat Scale Legend */}
              <div className="space-y-1.5">
                <p className="text-[10px] font-bold uppercase tracking-wider text-slate-500">
                  Prevalence Heat Scale
                </p>
                <div className="space-y-1 text-[10px] text-slate-700 tabular-nums">
                  {[
                    { c: "#881337", lbl: "80%+ (Severe Saturation)" },
                    { c: "#BE123C", lbl: "60–79% (Critical Belt)" },
                    { c: "#E11D48", lbl: "45–59% (High Risk)" },
                    { c: "#F97316", lbl: "35–44% (Near National Avg)" },
                    { c: "#F59E0B", lbl: "25–34% (Moderate)" },
                    { c: "#38BDF8", lbl: "15–24% (Lower Moderate)" },
                    { c: "#0F766E", lbl: "<15% (Lowest Belt)" },
                  ].map((item) => (
                    <div key={item.lbl} className="flex items-center gap-2">
                      <span className="w-3 h-3 rounded-xs shrink-0" style={{ backgroundColor: item.c }} />
                      <span>{item.lbl}</span>
                    </div>
                  ))}
                </div>
              </div>

              {/* Explicit Hotspot Callouts */}
              <div className="pt-2 border-t border-slate-100 space-y-1">
                <p className="text-[10px] font-bold uppercase tracking-wider text-rose-700">
                  Pinned Metro Hotspots
                </p>
                {hotspotData.map((h) => (
                  <div key={h.short} className="flex items-center justify-between text-[11px] tabular-nums">
                    <span className="text-slate-700 truncate">{h.short}</span>
                    <span className="font-mono font-bold text-rose-800">{h.dist.weighted_pct.toFixed(1)}%</span>
                  </div>
                ))}
              </div>
            </div>
          </div>
        </div>

        {/* Right: Interactive 67-Unit District Ranking */}
        <div className="lg:col-span-6 rounded-2xl border border-slate-200/90 bg-white p-5 shadow-xs flex flex-col space-y-3">
          <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-100 pb-3">
            <div>
              <h2 className="text-sm font-bold text-slate-900">
                {selectedDiv
                  ? `${divByCode[selectedDiv]?.name} Division — Districts (${filteredDistricts.length})`
                  : "District & City Corp Severity Ranking (67 Units)"}
              </h2>
              <p className="text-[11px] text-slate-500 mt-0.5">
                Dashed line = National weighted average ({nat.weighted_pct_5.toFixed(1)}%)
              </p>
            </div>
            {!selectedDiv && (
              <div className="inline-flex p-0.5 rounded-lg bg-slate-100 border border-slate-200 text-[11px] font-semibold">
                {[
                  { id: "top", lbl: "Top 15" },
                  { id: "bottom", lbl: "Lowest 15" },
                  { id: "all", lbl: "All 67" },
                ].map((opt) => (
                  <button
                    key={opt.id}
                    type="button"
                    onClick={() => setDistFilter(opt.id)}
                    className={`px-2 py-1 rounded-md transition cursor-pointer ${
                      distFilter === opt.id ? "bg-white text-teal-800 shadow-2xs" : "text-slate-600"
                    }`}
                  >
                    {opt.lbl}
                  </button>
                ))}
              </div>
            )}
          </div>

          <div className="relative">
            <Search className="w-3.5 h-3.5 text-slate-400 absolute left-3 top-1/2 -translate-y-1/2" />
            <input
              type="text"
              value={search}
              onChange={(e) => setSearch(e.target.value)}
              placeholder="Search any of 67 districts or City Corporations (e.g. Khulna, Dhaka, Natore)..."
              className="w-full rounded-lg border border-slate-300 bg-white pl-8 pr-3 py-1.5 text-xs text-slate-900 focus:border-teal-600 focus:outline-none"
            />
          </div>

          <div className="space-y-2 max-h-[360px] overflow-y-auto pr-1">
            {filteredDistricts.map((d) => (
              <div key={d.code} className="space-y-1">
                <div className="flex items-center justify-between text-xs gap-2">
                  <div className="flex items-center gap-1.5 min-w-0">
                    <span className="font-semibold text-slate-800 truncate">{d.name}</span>
                    <span className="text-[10px] text-slate-400 shrink-0">{d.division_name}</span>
                  </div>
                  <div className="flex items-center gap-2 font-mono text-[11px] tabular-nums shrink-0">
                    <span className="text-slate-400">{d.elevated_n}/{d.n}</span>
                    <span className="text-slate-500 hidden sm:inline">{d.median_bll} µg/dL</span>
                    <span
                      className="font-bold px-1.5 py-0.5 rounded text-white text-[10px] min-w-[46px] text-right"
                      style={{ backgroundColor: prevalenceColor(d.weighted_pct) }}
                    >
                      {d.weighted_pct.toFixed(1)}%
                    </span>
                  </div>
                </div>
                <div className="relative h-2 rounded-full bg-slate-100 overflow-hidden">
                  <div
                    className="h-full rounded-full transition-all duration-300"
                    style={{
                      width: `${Math.min(100, d.weighted_pct)}%`,
                      backgroundColor: prevalenceColor(d.weighted_pct),
                    }}
                  />
                  <div
                    className="absolute top-0 bottom-0 w-px border-l border-dashed border-slate-900/60"
                    style={{ left: `${nat.weighted_pct_5}%` }}
                    title={`National avg: ${nat.weighted_pct_5}%`}
                  />
                </div>
              </div>
            ))}
          </div>
        </div>
      </div>

      {/* VISUAL 2: GLOBAL FEATURE IMPACT (FOREST PLOT + 15-FEATURE IMPORTANCE) */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-5">
        {/* Left: Non-Geographic Adjusted Odds Ratio Forest Plot */}
        <div className="lg:col-span-7 rounded-2xl border border-slate-200/90 bg-white p-5 shadow-xs space-y-3.5">
          <div className="border-b border-slate-100 pb-3">
            <h2 className="text-sm font-bold text-slate-900 flex items-center gap-1.5">
              <BarChart3 className="w-4 h-4 text-teal-700" />
              Global Household Feature Effects (Adjusted Odds Ratios)
            </h2>
            <p className="text-[11px] text-slate-500 mt-0.5">
              Independent effect of each non-geographic feature in Logistic Regression after controlling for all 67 districts.
            </p>
          </div>

          <div className="grid grid-cols-2 text-[10px] font-bold uppercase tracking-wider px-1">
            <span className="text-teal-700">← Protective (OR &lt; 1.00×)</span>
            <span className="text-rose-700 text-right">Increases Risk (OR &gt; 1.00×) →</span>
          </div>

          <div className="space-y-2.5">
            {topORs.map((item) => {
              const isRisk = item.log_odds > 0;
              const pct = Math.min(100, (Math.abs(item.log_odds) / maxAbsOR) * 100);
              return (
                <div key={item.feature} className="space-y-1">
                  <div className="flex items-center justify-between gap-2 text-xs">
                    <div className="flex items-center gap-2 min-w-0">
                      <span className="font-medium text-slate-800 truncate">{item.label}</span>
                      <span className="text-[9px] px-1.5 py-0.5 rounded bg-slate-100 text-slate-500 shrink-0 hidden sm:inline">
                        {item.category}
                      </span>
                    </div>
                    <div className="flex items-center gap-1.5 font-mono tabular-nums shrink-0">
                      <span className={`text-[11px] font-semibold ${isRisk ? "text-rose-700" : "text-teal-700"}`}>
                        {isRisk ? "+" : ""}{item.log_odds.toFixed(3)}
                      </span>
                      <span
                        className={`px-1.5 py-0.5 rounded text-[10px] font-bold ${
                          isRisk
                            ? "bg-rose-50 text-rose-700 border border-rose-200"
                            : "bg-teal-50 text-teal-700 border border-teal-200"
                        }`}
                      >
                        {item.odds_ratio.toFixed(2)}×
                      </span>
                    </div>
                  </div>
                  <div className="relative grid grid-cols-2 h-2 rounded-full bg-slate-100 overflow-hidden">
                    <div className="flex justify-end border-r border-slate-400/80 pr-px">
                      {!isRisk && (
                        <div
                          className="h-full rounded-l-full bg-teal-600"
                          style={{ width: `${pct}%` }}
                        />
                      )}
                    </div>
                    <div className="flex justify-start pl-px">
                      {isRisk && (
                        <div
                          className="h-full rounded-r-full bg-rose-600"
                          style={{ width: `${pct}%` }}
                        />
                      )}
                    </div>
                  </div>
                </div>
              );
            })}
          </div>
        </div>

        {/* Right: 15-Feature Population Impact Ranking */}
        <div className="lg:col-span-5 rounded-2xl border border-slate-200/90 bg-white p-5 shadow-xs space-y-3.5">
          <div className="flex items-start justify-between gap-2 border-b border-slate-100 pb-3">
            <div>
              <h2 className="text-sm font-bold text-slate-900">Global Feature Importance</h2>
              <p className="text-[11px] text-slate-500 mt-0.5">
                Population SD of log-odds shift across n = 10,622 children
              </p>
            </div>
            <div className="inline-flex p-0.5 rounded-lg bg-slate-100 border border-slate-200 text-[10px] font-semibold shrink-0">
              <button
                type="button"
                onClick={() => setIncludeGeoImp(false)}
                className={`px-2 py-1 rounded-md cursor-pointer transition ${
                  !includeGeoImp ? "bg-white text-teal-800 shadow-2xs" : "text-slate-600"
                }`}
              >
                12 Home
              </button>
              <button
                type="button"
                onClick={() => setIncludeGeoImp(true)}
                className={`px-2 py-1 rounded-md cursor-pointer transition ${
                  includeGeoImp ? "bg-white text-teal-800 shadow-2xs" : "text-slate-600"
                }`}
              >
                All 15
              </button>
            </div>
          </div>

          <div className="space-y-2.5">
            {activeImp.map((row) => {
              const pct = Math.min(100, (row.log_odds_sd / maxImpSD) * 100);
              const share = includeGeoImp ? row.share_all_pct : row.share_household_pct;
              return (
                <div key={row.factor} className="space-y-1">
                  <div className="flex items-center justify-between gap-2 text-xs">
                    <span className="font-medium text-slate-800 truncate flex items-center gap-1.5">
                      {row.factor}
                      {row.is_geographic && (
                        <span className="text-[9px] font-bold px-1.5 py-0.5 rounded bg-rose-100 text-rose-800">
                          GEO
                        </span>
                      )}
                    </span>
                    <span className="font-mono text-[11px] text-slate-700 tabular-nums shrink-0">
                      SD {row.log_odds_sd.toFixed(3)} · <strong>{share.toFixed(1)}%</strong>
                    </span>
                  </div>
                  <div className="h-2 rounded-full bg-slate-100 overflow-hidden">
                    <div
                      className={`h-full rounded-full transition-all duration-300 ${
                        row.is_geographic ? "bg-rose-600" : "bg-teal-600"
                      }`}
                      style={{ width: `${pct}%` }}
                    />
                  </div>
                </div>
              );
            })}
          </div>

          <p className="text-[11px] text-slate-500 pt-2 border-t border-slate-100 leading-relaxed">
            Toggle <strong>All 15</strong> vs. <strong>12 Home</strong> to show examiners why District/Division dominates national triage while Drinking Water, Floor, Wall, Paint, and Pica still separate risk within homes.
          </p>
        </div>
      </div>

      {/* VISUAL 3 & 4: RISK-TIER LIFT CHART + FEATURE ABLATION LADDER */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-5">
        {/* Visual 3: Risk-Tier Stratification / Lift */}
        <div className="lg:col-span-6 rounded-2xl border border-slate-200/90 bg-white p-5 shadow-xs space-y-4">
          <div className="border-b border-slate-100 pb-3">
            <h2 className="text-sm font-bold text-slate-900 flex items-center gap-1.5">
              <ShieldAlert className="w-4 h-4 text-rose-700" />
              Out-of-Fold Risk Tier Stratification & Lift
            </h2>
            <p className="text-[11px] text-slate-500 mt-0.5">
              Observed MICS 2025 weighted blood-lead rate (≥ 5 µg/dL) inside each predicted tier
            </p>
          </div>

          <div className="relative pt-4 pb-2">
            {/* National Avg Dashed Line */}
            <div
              className="absolute left-0 right-0 border-t border-dashed border-slate-500 z-10 pointer-events-none flex justify-end"
              style={{ bottom: `${(nat.weighted_pct_5 / maxTierPct) * 180 + 44}px` }}
            >
              <span className="text-[10px] font-mono font-semibold bg-white/90 px-1.5 text-slate-600 -mt-2.5">
                National Avg {nat.weighted_pct_5.toFixed(1)}%
              </span>
            </div>

            <div className="grid grid-cols-4 gap-3 items-end h-[224px]">
              {data.risk_tiers.map((t) => {
                const barH = Math.max(12, (t.observed_weighted_pct / maxTierPct) * 180);
                const colorMap = {
                  Low: "bg-emerald-600",
                  Moderate: "bg-sky-600",
                  High: "bg-amber-500",
                  "Very High": "bg-rose-700",
                };
                return (
                  <div key={t.tier} className="flex flex-col items-center justify-end h-full">
                    <span className="font-mono text-xs font-bold text-slate-900 tabular-nums mb-1">
                      {t.observed_weighted_pct.toFixed(1)}%
                    </span>
                    <div
                      className={`w-full max-w-[72px] rounded-t-xl transition-all duration-300 ${
                        colorMap[t.tier] || "bg-teal-600"
                      }`}
                      style={{ height: `${barH}px` }}
                    />
                    <div className="text-center mt-2">
                      <p className="text-xs font-bold text-slate-800">{t.tier}</p>
                      <p className="text-[10px] font-mono text-slate-500 tabular-nums">
                        {t.lift_vs_national.toFixed(2)}× · n={t.n_children.toLocaleString()}
                      </p>
                    </div>
                  </div>
                );
              })}
            </div>
          </div>
        </div>

        {/* Visual 4: Feature Ablation Ladder */}
        <div className="lg:col-span-6 rounded-2xl border border-slate-200/90 bg-white p-5 shadow-xs space-y-4">
          <div className="border-b border-slate-100 pb-3">
            <h2 className="text-sm font-bold text-slate-900 flex items-center gap-1.5">
              <Layers className="w-4 h-4 text-teal-700" />
              Feature Ablation Ladder (446 Columns → 15 Questions)
            </h2>
            <p className="text-[11px] text-slate-500 mt-0.5">
              5-Fold PSU-grouped weighted ROC-AUC across progressive feature & threshold tiers
            </p>
          </div>

          <div className="space-y-3">
            {data.ablation_ladder.map((step) => {
              const isProd = step.id === "T3_Parent_Full";
              const barPct = Math.max(8, ((step.roc_auc - 0.5) / 0.35) * 100);
              return (
                <div
                  key={step.id}
                  className={`rounded-xl border p-3 space-y-1.5 ${
                    isProd ? "border-teal-300 bg-teal-50/60" : "border-slate-100 bg-slate-50/70"
                  }`}
                >
                  <div className="flex items-center justify-between gap-2 text-xs">
                    <span className="font-bold text-slate-900">{step.label}</span>
                    <div className="flex items-center gap-2 font-mono tabular-nums shrink-0">
                      <span className="font-bold text-slate-900">AUC {step.roc_auc.toFixed(4)}</span>
                      <span
                        className={`text-[10px] font-bold px-1.5 py-0.5 rounded ${
                          step.delta_vs_geo >= 0
                            ? "bg-teal-100 text-teal-800"
                            : "bg-slate-200 text-slate-700"
                        }`}
                      >
                        {step.delta_vs_geo >= 0 ? "+" : ""}
                        {step.delta_vs_geo.toFixed(4)} vs T1
                      </span>
                    </div>
                  </div>
                  <div className="h-2 rounded-full bg-slate-200/80 overflow-hidden">
                    <div
                      className={`h-full rounded-full ${isProd ? "bg-teal-700" : "bg-slate-500"}`}
                      style={{ width: `${Math.min(100, barPct)}%` }}
                    />
                  </div>
                  <div className="flex items-center justify-between text-[10px] text-slate-500 tabular-nums">
                    <span className="truncate">{step.note}</span>
                    <span className="shrink-0 ml-2">Brier {step.brier.toFixed(4)} · n={step.n.toLocaleString()}</span>
                  </div>
                </div>
              );
            })}
          </div>
        </div>
      </div>
    </div>
  );
}
