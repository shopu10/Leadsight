import { useEffect, useMemo, useState } from "react";
import {
  Loader2,
  MapPin,
  Search,
  PieChart,
  BarChart3,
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

function DomainDonutChart({ slices, activeDomain, onSelectDomain, scopeLabel, totalCount }) {
  const [hovered, setHovered] = useState(null);
  const R = 72;
  const C = 2 * Math.PI * R;

  let cumulative = 0;
  const arcs = slices.map((s) => {
    const frac = s.share_pct / 100;
    const segLen = Math.max(0, frac * C - 2);
    const offset = -cumulative * C;
    cumulative += frac;
    return { ...s, segLen, offset };
  });

  const focused =
    arcs.find((a) => a.domain === hovered) ||
    arcs.find((a) => a.domain === activeDomain) ||
    null;

  return (
    <div className="flex flex-col items-center space-y-4">
      <div className="relative w-[220px] h-[220px]">
        <svg viewBox="0 0 220 220" className="w-full h-full -rotate-90 select-none">
          <circle cx="110" cy="110" r={R} fill="none" stroke="#F1F5F9" strokeWidth="26" />
          {arcs.map((a) => {
            const isSelected = activeDomain === a.domain;
            const isDimmed = activeDomain && !isSelected;
            return (
              <circle
                key={a.domain}
                cx="110"
                cy="110"
                r={R}
                fill="none"
                stroke={a.color}
                strokeWidth={isSelected || hovered === a.domain ? "31" : "26"}
                strokeDasharray={`${a.segLen} ${C}`}
                strokeDashoffset={a.offset}
                opacity={isDimmed ? 0.3 : 1}
                onMouseEnter={() => setHovered(a.domain)}
                onMouseLeave={() => setHovered(null)}
                onClick={() => onSelectDomain(isSelected ? null : a.domain)}
                className="cursor-pointer transition-all duration-200"
              />
            );
          })}
        </svg>

        <div className="absolute inset-0 flex flex-col items-center justify-center text-center pointer-events-none px-8">
          {focused ? (
            <>
              <span
                className="text-[10px] font-bold uppercase tracking-wider"
                style={{ color: focused.color }}
              >
                {focused.domain}
              </span>
              <span className="text-2xl font-bold text-slate-900 tabular-nums mt-0.5">
                {focused.share_pct.toFixed(1)}%
              </span>
              <span className="text-[10px] text-slate-500">
                {focused.feature_count} model features
              </span>
            </>
          ) : (
            <>
              <span className="text-[10px] font-bold uppercase tracking-wider text-slate-500">
                {scopeLabel}
              </span>
              <span className="text-2xl font-bold text-slate-900 tabular-nums mt-0.5">
                {totalCount}
              </span>
              <span className="text-[10px] text-slate-500">Click slice to filter</span>
            </>
          )}
        </div>
      </div>

      <div className="w-full space-y-1.5">
        {arcs.map((a) => {
          const isSelected = activeDomain === a.domain;
          return (
            <button
              key={a.domain}
              type="button"
              onClick={() => onSelectDomain(isSelected ? null : a.domain)}
              onMouseEnter={() => setHovered(a.domain)}
              onMouseLeave={() => setHovered(null)}
              className={`w-full flex items-center justify-between gap-2 px-3 py-2 rounded-xl border text-xs transition cursor-pointer ${
                isSelected
                  ? "border-slate-800 bg-slate-900 text-white"
                  : "border-slate-100 bg-slate-50/80 hover:border-slate-300 text-slate-800"
              }`}
            >
              <div className="flex items-center gap-2 min-w-0">
                <span className="w-2.5 h-2.5 rounded-full shrink-0" style={{ backgroundColor: a.color }} />
                <span className="font-semibold truncate">{a.domain}</span>
                <span className={`text-[10px] ${isSelected ? "text-slate-300" : "text-slate-500"}`}>
                  ({a.feature_count})
                </span>
              </div>
              <span className="font-mono font-bold tabular-nums shrink-0">{a.share_pct.toFixed(1)}%</span>
            </button>
          );
        })}
      </div>
    </div>
  );
}

export default function EpidemiologyInsights() {
  const [data, setData] = useState(null);
  const [error, setError] = useState(null);
  const [selectedDiv, setSelectedDiv] = useState(null);
  const [hoveredGeo, setHoveredGeo] = useState(null);
  const [distFilter, setDistFilter] = useState("top");
  const [search, setSearch] = useState("");
  const [pieScope, setPieScope] = useState("all");
  const [selectedDomain, setSelectedDomain] = useState(null);
  const [sortBy, setSortBy] = useState("weight");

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

  const visibleFeatures = useMemo(() => {
    if (!data || !data.features_15) return [];
    let list = data.features_15;
    if (pieScope === "home") {
      list = list.filter((f) => !f.is_geographic);
    }
    if (selectedDomain) {
      list = list.filter((f) => f.domain === selectedDomain);
    }
    const sorted = [...list];
    if (sortBy === "weight") {
      sorted.sort((a, b) => b.log_odds_sd - a.log_odds_sd);
    } else if (sortBy === "corr") {
      sorted.sort((a, b) => b.data_assoc - a.data_assoc);
    } else {
      sorted.sort((a, b) => b.prevalence_spread_pp - a.prevalence_spread_pp);
    }
    return sorted;
  }, [data, pieScope, selectedDomain, sortBy]);

  if (error) {
    return (
      <div className="rounded-2xl border border-rose-200 bg-rose-50 p-6 text-sm text-rose-800">
        Failed to load epidemiology insights: {error}
      </div>
    );
  }

  if (!data || !data.features_15) {
    return (
      <div className="flex items-center justify-center gap-2 py-16 text-slate-500">
        <Loader2 className="w-5 h-5 animate-spin text-teal-700" /> Loading Bangladesh map & 15-feature analytics...
      </div>
    );
  }

  const nat = data.national;
  const activeSlices =
    pieScope === "all" ? data.domain_shares_all : data.domain_shares_household;
  const weightKey = pieScope === "all" ? "weight_share_all_pct" : "weight_share_home_pct";
  const maxWeight = Math.max(1, ...visibleFeatures.map((f) => f[weightKey]));
  const maxAssoc = Math.max(0.05, ...visibleFeatures.map((f) => f.data_assoc));
  const maxTierPct = Math.max(85, ...data.risk_tiers.map((t) => t.observed_weighted_pct));

  const handleScopeSwitch = (nextScope) => {
    setPieScope(nextScope);
    if (nextScope === "home" && selectedDomain === "Geography") {
      setSelectedDomain(null);
    }
  };

  return (
    <div className="space-y-5">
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
            label: "Production Model Inputs",
            val: "15 Features",
            sub: "3 geographic + 12 parent-accessible home/habit inputs",
          },
          {
            label: "Model Weight Split",
            val: `${nat.geo_weight_share_pct.toFixed(1)}% / ${nat.home_weight_share_pct.toFixed(1)}%`,
            sub: "Geography prior vs. 12 household factors",
          },
        ].map((k) => (
          <div key={k.label} className="rounded-xl border border-slate-200/90 bg-white px-4 py-3 shadow-xs">
            <p className="text-[10px] font-bold uppercase tracking-wider text-slate-500">{k.label}</p>
            <p className="text-xl font-bold text-slate-900 mt-0.5 tabular-nums">{k.val}</p>
            <p className="text-[11px] text-slate-500 mt-0.5 truncate">{k.sub}</p>
          </div>
        ))}
      </div>

      {/* ROW 1: BANGLADESH EXPOSURE MAP + 67-UNIT DISTRICT EXPLORER */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-5">
        <div className="lg:col-span-6 rounded-2xl border border-slate-200/90 bg-white p-5 shadow-xs space-y-3">
          <div className="flex items-start justify-between gap-2 border-b border-slate-100 pb-3">
            <div>
              <h2 className="text-sm font-bold text-slate-900 flex items-center gap-1.5">
                <MapPin className="w-4 h-4 text-rose-700" />
                Bangladesh Childhood Lead Exposure Map (≥ 5 µg/dL)
              </h2>
              <p className="text-[11px] text-slate-500 mt-0.5">
                Deeper red = higher MICS 2025 weighted prevalence. Click any division to filter districts.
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
                <text x="155" y="418" textAnchor="middle" fontSize="9.5" fontStyle="italic" fill="#64748B" opacity="0.7">
                  Bay of Bengal
                </text>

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

            <div className="sm:col-span-4 space-y-3">
              <div className="rounded-xl border border-slate-200 bg-slate-50/90 p-3 min-h-[118px] flex flex-col justify-between">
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

      {/* ROW 2: 4-DOMAIN WEIGHT DONUT + EXACT 15-FEATURE WEIGHT VS. DATA CORRELATION */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-5">
        <div className="lg:col-span-5 rounded-2xl border border-slate-200/90 bg-white p-5 shadow-xs space-y-4">
          <div className="flex items-start justify-between gap-2 border-b border-slate-100 pb-3">
            <div>
              <h2 className="text-sm font-bold text-slate-900 flex items-center gap-1.5">
                <PieChart className="w-4 h-4 text-teal-700" />
                15-Feature Weight Share by Domain
              </h2>
              <p className="text-[11px] text-slate-500 mt-0.5">
                Share of Logistic Regression log-odds variance across Bangladesh
              </p>
            </div>
            <div className="inline-flex p-0.5 rounded-lg bg-slate-100 border border-slate-200 text-[10px] font-semibold shrink-0">
              <button
                type="button"
                onClick={() => handleScopeSwitch("all")}
                className={`px-2 py-1 rounded-md cursor-pointer transition ${
                  pieScope === "all" ? "bg-white text-teal-800 shadow-2xs" : "text-slate-600"
                }`}
              >
                All 15
              </button>
              <button
                type="button"
                onClick={() => handleScopeSwitch("home")}
                className={`px-2 py-1 rounded-md cursor-pointer transition ${
                  pieScope === "home" ? "bg-white text-teal-800 shadow-2xs" : "text-slate-600"
                }`}
              >
                12 Home
              </button>
            </div>
          </div>

          <DomainDonutChart
            slices={activeSlices}
            activeDomain={selectedDomain}
            onSelectDomain={setSelectedDomain}
            scopeLabel={pieScope === "all" ? "All Features" : "Home Only"}
            totalCount={pieScope === "all" ? 15 : 12}
          />

          {selectedDomain && (
            <button
              type="button"
              onClick={() => setSelectedDomain(null)}
              className="w-full py-1.5 rounded-lg border border-slate-200 bg-slate-50 hover:bg-slate-100 text-xs font-semibold text-slate-700 flex items-center justify-center gap-1.5 cursor-pointer"
            >
              <RotateCcw className="w-3 h-3" /> Show all domains in feature chart
            </button>
          )}
        </div>

        <div className="lg:col-span-7 rounded-2xl border border-slate-200/90 bg-white p-5 shadow-xs space-y-3.5">
          <div className="flex flex-wrap items-start justify-between gap-2 border-b border-slate-100 pb-3">
            <div>
              <h2 className="text-sm font-bold text-slate-900 flex items-center gap-1.5">
                <BarChart3 className="w-4 h-4 text-teal-700" />
                {selectedDomain
                  ? `${selectedDomain} Features (${visibleFeatures.length})`
                  : pieScope === "all"
                    ? "All 15 Model Features: Weight vs. Data Correlation"
                    : "12 Household Features: Weight vs. Data Correlation"}
              </h2>
              <p className="text-[11px] text-slate-500 mt-0.5">
                Top bar = Model weight share · Bottom bar = Raw MICS 2025 association with ≥5 µg/dL (Cramér&apos;s V / |r|)
              </p>
            </div>

            <div className="inline-flex p-0.5 rounded-lg bg-slate-100 border border-slate-200 text-[10px] font-semibold shrink-0">
              {[
                { id: "weight", lbl: "By Weight" },
                { id: "corr", lbl: "By Corr." },
                { id: "spread", lbl: "By Risk Gap" },
              ].map((opt) => (
                <button
                  key={opt.id}
                  type="button"
                  onClick={() => setSortBy(opt.id)}
                  className={`px-2 py-1 rounded-md cursor-pointer transition ${
                    sortBy === opt.id ? "bg-white text-teal-800 shadow-2xs" : "text-slate-600"
                  }`}
                >
                  {opt.lbl}
                </button>
              ))}
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-4 text-[10px] font-semibold text-slate-600">
            <span className="inline-flex items-center gap-1.5">
              <span className="w-3 h-2 rounded-xs bg-teal-600" />
              Model Weight Share (% of log-odds SD)
            </span>
            <span className="inline-flex items-center gap-1.5">
              <span className="w-3 h-2 rounded-xs bg-indigo-500" />
              Data Association with Lead (0–1 scale: V or |r|)
            </span>
          </div>

          <div className="space-y-3 max-h-[430px] overflow-y-auto pr-1">
            {visibleFeatures.map((f) => {
              const wPct = f[weightKey];
              const wBar = Math.max(2, (wPct / maxWeight) * 100);
              const cBar = Math.max(2, (f.data_assoc / maxAssoc) * 100);
              const corrText =
                f.signed_r !== null
                  ? `r=${f.signed_r >= 0 ? "+" : ""}${f.signed_r.toFixed(3)}`
                  : `V=${f.data_assoc.toFixed(3)}`;

              return (
                <div key={f.factor} className="space-y-1">
                  <div className="flex items-center justify-between gap-2 text-xs">
                    <div className="flex items-center gap-1.5 min-w-0">
                      <span
                        className="w-2 h-2 rounded-full shrink-0"
                        style={{ backgroundColor: f.color }}
                      />
                      <span className="font-semibold text-slate-800 truncate">{f.factor}</span>
                    </div>
                    <div className="flex items-center gap-2 font-mono text-[10.5px] tabular-nums shrink-0">
                      <span className="font-bold text-slate-900">Wt {wPct.toFixed(1)}%</span>
                      <span className="text-indigo-700 font-semibold">{corrText}</span>
                      <span className="text-slate-500 hidden sm:inline">
                        Δ {f.prevalence_spread_pp.toFixed(1)} pp
                      </span>
                    </div>
                  </div>

                  <div className="space-y-1">
                    <div className="h-1.5 rounded-full bg-slate-100 overflow-hidden">
                      <div
                        className="h-full rounded-full transition-all duration-300"
                        style={{ width: `${Math.min(100, wBar)}%`, backgroundColor: f.color }}
                      />
                    </div>
                    <div className="h-1.5 rounded-full bg-slate-100 overflow-hidden">
                      <div
                        className="h-full rounded-full bg-indigo-500/85 transition-all duration-300"
                        style={{ width: `${Math.min(100, cBar)}%` }}
                      />
                    </div>
                  </div>
                </div>
              );
            })}
          </div>
        </div>
      </div>

      {/* ROW 3: CLINICAL RISK-TIER STRATIFICATION */}
      <div className="rounded-2xl border border-slate-200/90 bg-white p-5 shadow-xs space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-100 pb-3">
          <div>
            <h2 className="text-sm font-bold text-slate-900 flex items-center gap-1.5">
              <ShieldAlert className="w-4 h-4 text-rose-700" />
              Out-of-Fold Clinical Risk-Tier Stratification (15-Feature Production Model)
            </h2>
            <p className="text-[11px] text-slate-500 mt-0.5">
              Observed MICS 2025 weighted blood-lead rate (≥ 5 µg/dL) inside each predicted tier vs. {nat.weighted_pct_5.toFixed(1)}% national average
            </p>
          </div>
        </div>

        <div className="relative pt-4 pb-2 max-w-3xl mx-auto">
          <div
            className="absolute left-0 right-0 border-t border-dashed border-slate-500 z-10 pointer-events-none flex justify-end"
            style={{ bottom: `${(nat.weighted_pct_5 / maxTierPct) * 160 + 44}px` }}
          >
            <span className="text-[10px] font-mono font-semibold bg-white/90 px-1.5 text-slate-600 -mt-2.5">
              National Avg {nat.weighted_pct_5.toFixed(1)}%
            </span>
          </div>

          <div className="grid grid-cols-4 gap-4 items-end h-[204px]">
            {data.risk_tiers.map((t) => {
              const barH = Math.max(12, (t.observed_weighted_pct / maxTierPct) * 160);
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
                    className={`w-full max-w-[84px] rounded-t-xl transition-all duration-300 ${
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
    </div>
  );
}
