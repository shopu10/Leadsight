import { useEffect, useMemo, useState } from "react";
import {
  Loader2,
  MapPin,
  Search,
  PieChart,
  BarChart3,
  House,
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
  return pct >= 45 || pct < 15 ? "#FFFFFF" : "#0F172A";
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
                style={{ color: "#334155" }}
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
              aria-pressed={isSelected}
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
  const [view,setView] = useState(0);
  const [selectedDiv, setSelectedDiv] = useState(null);
  const [hoveredGeo, setHoveredGeo] = useState(null);
  const [distFilter, setDistFilter] = useState("top");
  const [search, setSearch] = useState("");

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
    let list = [...data.districts].sort((a,b) => b.weighted_pct - a.weighted_pct);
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

  if (!data || !data.features_15 || !data.divisions?.length) {
    return (
      <div className="flex items-center justify-center gap-2 py-16 text-slate-500">
        <Loader2 className="w-5 h-5 animate-spin text-teal-700" /> Loading Bangladesh map & 15-feature analytics...
      </div>
    );
  }

  const nat = data.national;
  const ranked = [...data.divisions].sort((a,b) => b.weighted_pct - a.weighted_pct);
  const high = ranked[0], low = ranked[ranked.length - 1];
  const focus = divByCode[selectedDiv];
  const chooseDivision = code => {
    setSelectedDiv(code);
    setSearch("");
    setDistFilter("top");
  };

  return (
    <div className="space-y-5">
      <AnalysisHeader view={view} setView={setView}/>
      <div hidden={view!==0} className="space-y-5">
      <section className="rounded-2xl border border-slate-200 bg-white shadow-xs overflow-hidden">
        <div className="grid md:grid-cols-3 gap-5 p-5 sm:px-7 tabular-nums">
          <div>
            <p className="text-xs font-semibold text-slate-500">National prevalence</p>
            <strong className="block text-3xl text-teal-800 my-1">{nat.weighted_pct_5.toFixed(1)}%</strong>
            <p className="text-xs text-slate-600">Weighted to represent the survey population</p>
          </div>
          <div>
            <p className="text-xs font-semibold text-slate-500">Share of children in the sample</p>
            <strong className="block text-3xl text-slate-900 my-1">{(100 * nat.elevated_n / nat.n_children).toFixed(1)}%</strong>
            <p className="text-xs text-slate-600">{nat.elevated_n.toLocaleString()} of {nat.n_children.toLocaleString()} measured children · unweighted</p>
          </div>
          <div aria-live="polite">
            <p className="text-xs font-semibold text-slate-500">{focus ? focus.name + " division" : "Range across divisions"}</p>
            <strong className="block text-3xl text-slate-900 my-1">{focus ? focus.weighted_pct.toFixed(1) + "%" : low.weighted_pct.toFixed(1) + "% – " + high.weighted_pct.toFixed(1) + "%"}</strong>
            <p className="text-xs text-slate-600">{focus ? comparison(focus.weighted_pct, nat.weighted_pct_5) : low.name + " to " + high.name}</p>
          </div>
        </div>
      </section>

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
                onClick={() => chooseDivision(null)}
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
                      onClick={() => chooseDivision(isSel ? null : code)}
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
                      chooseDivision(h.dist.division_code);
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
                    { c: "#881337", lbl: "≥80%" },
                    { c: "#BE123C", lbl: "60–<80%" },
                    { c: "#E11D48", lbl: "45–<60%" },
                    { c: "#F97316", lbl: "35–<45%" },
                    { c: "#F59E0B", lbl: "25–<35%" },
                    { c: "#38BDF8", lbl: "15–<25%" },
                    { c: "#0F766E", lbl: "<15%" },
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
                  : "Districts and city corporations"}
              </h2>
              <p className="text-[11px] text-slate-500 mt-0.5">
                Dashed line marks the national estimate ({nat.weighted_pct_5.toFixed(1)}%). Counts show elevated results / children measured.
              </p>
            </div>
            {!selectedDiv && !search.trim() && (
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
              aria-label="Search geographic areas" placeholder={selectedDiv ? "Search this division…" : "Search a district, city corporation or division…"}
              className="w-full rounded-lg border border-slate-300 bg-white pl-8 pr-3 py-1.5 text-xs text-slate-900 focus:border-teal-600 focus:outline-none"
            />
          </div>

          <div className="space-y-2 max-h-[360px] overflow-y-auto pr-1">
            {!filteredDistricts.length && <p role="status" className="text-sm text-slate-500">No matching areas. Try a shorter name or clear the search.</p>}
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
                      style={{ backgroundColor: prevalenceColor(d.weighted_pct), color: prevalenceTextColor(d.weighted_pct) }}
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

      <AreaComparison key={selectedDiv || "all"} districts={data.districts} focus={focus} national={nat.weighted_pct_5}/>

      <section className="rounded-2xl border border-slate-200 bg-white shadow-xs p-5 sm:p-6">
        <div className="flex flex-wrap items-start justify-between gap-3">
          <div>
            <h2 className="text-base font-bold text-slate-900">Compare all eight divisions</h2>
            <p className="text-xs text-slate-600 mt-1">Select a row to filter the map and district list. The vertical marker shows the national estimate.</p>
          </div>
          {focus && <button type="button" className="text-xs font-bold text-teal-800 p-2 underline" onClick={() => chooseDivision(null)}>Clear selection</button>}
        </div>
        <div className="my-4 space-y-1">
          {ranked.map(d => (
            <button key={d.code} type="button" aria-pressed={String(d.code) === selectedDiv}
              onClick={() => chooseDivision(String(d.code) === selectedDiv ? null : String(d.code))}
              className="grid w-full gap-x-3 gap-y-1 items-center text-left grid-cols-[6rem_1fr_4rem] sm:grid-cols-[8rem_1fr_5rem_7rem] p-2 rounded-lg hover:bg-slate-50 aria-pressed:ring-2 aria-pressed:ring-teal-600 cursor-pointer">
              <span className="text-xs font-bold text-slate-800">{d.name}</span>
              <RateBar pct={d.weighted_pct} reference={nat.weighted_pct_5}/>
              <span className="text-right text-sm font-bold tabular-nums text-slate-900">{d.weighted_pct.toFixed(1)}%</span>
              <span className="col-span-3 sm:col-span-1 sm:text-right text-xs text-slate-500">n = {d.n.toLocaleString()}</span>
            </button>
          ))}
        </div>
        <p className="text-sm text-slate-700"><strong>{high.name}</strong> and <strong>{low.name}</strong> differ by {(high.weighted_pct-low.weighted_pct).toFixed(1)} percentage points.</p>
        <p className="mt-2 text-xs text-slate-500">Bars run from 0 to 100%. Sample sizes are unweighted. Rankings use point estimates and do not show statistical significance.</p>
      </section>

      </div>
      <div hidden={view!==1} className="space-y-5">
      <section className="space-y-3">
        <div>
          <h2 className="text-lg font-bold text-slate-900">National patterns by residence and wealth</h2>
          <p className="text-xs text-slate-600 mt-1">Bangladesh MICS 2025 · Fixed survey estimates from the LeadSight EDA summary. Map filters apply only to geographic results.</p>
        </div>
        <div className="grid lg:grid-cols-2 gap-5">
          <NationalChart title="Place of residence" rows={residence} digits={2}>
            <strong>16.14 percentage points</strong> separate urban and rural prevalence. Rural children account for 70.73% of the weighted population, so the national estimate is closer to the rural rate.
          </NationalChart>
          <NationalChart title="Household wealth quintile" rows={wealth} digits={2}>
            The richest group is <strong>21.64 percentage points</strong> above the poorest. These estimates do not adjust for district or residence and cannot establish a cause.
          </NationalChart>
        </div>
        <ResidenceImpact/>
        <p className="text-xs text-slate-500">Source: LeadSight_EDA_Summary_Dataset.csv · Wealth confidence intervals come from F-05. The summary does not supply wealth subgroup counts.</p>
      </section>

      <WealthStudy/>

      </div>
      <div hidden={view!==2}><HouseholdExplorer/></div>
      <div hidden={view!==3}><ModelGuide data={data}/></div>
    </div>
  );
}

const urbanInk = "#2563eb", ruralInk = "#0d9488";
const sections = [
  ["Geographic distribution", MapPin, "#0369a1", "Where is elevated blood lead most common?"],
  ["Socioeconomic inequality", BarChart3, "#be123c", "How do residence and wealth relate to exposure?"],
  ["Household & environment", House, "#b45309", "How do household conditions compare?"],
  ["How the model works", PieChart, "#0f766e", "What shapes the model’s predictions?"]
];

function AnalysisHeader({view,setView}) {
  const scale = [[0,"<15"],[15,"15–<25"],[25,"25–<35"],[35,"35–<45"],[45,"45–<60"],[60,"60–<80"],[80,"≥80"]];
  return <>
    <div role="group" aria-label="Spatial analysis view" className="grid grid-cols-2 lg:grid-cols-4 gap-2">
      {sections.map(([label,Icon,ink],i)=>
        <button key={label} type="button" aria-pressed={view===i} onClick={()=>setView(i)}
          className="flex items-center justify-center gap-2 py-3 px-2 rounded-xl font-semibold text-xs sm:text-sm cursor-pointer border transition-shadow hover:shadow-md focus-visible:outline-2 focus-visible:outline-offset-2"
          style={{background:view===i?ink:ink+"0b",borderColor:ink+"55",color:view===i?"white":ink}}>
          <Icon size={17} className="shrink-0"/>{label}
        </button>)}
    </div>
    <div className="rounded-2xl overflow-hidden shadow-xs bg-white border border-slate-200">
      <div className="px-5 py-5 sm:px-7 text-white" style={{background:"linear-gradient(110deg,#10283d 5%, "+sections[view][2]+")"}}>
        <div className="text-[11px] uppercase tracking-widest font-semibold opacity-90">Bangladesh · MICS 2025 · Ages 12–59 months</div>
        <h2 className="mt-1 text-xl sm:text-2xl font-bold">{sections[view][3]}</h2>
        <p className="mt-1 text-sm opacity-95">{view===3?"Logistic regression · Select a factor to explore its role in the score.":"Survey-weighted prevalence of blood lead ≥5 µg/dL"}</p>
      </div>
      <div className="h-1.5 flex" aria-hidden="true">{scale.map(([v])=><span key={v} className="flex-1" style={{background:prevalenceColor(v)}}/>)}</div>
      <div className="px-5 py-3 flex items-center flex-wrap gap-x-4 gap-y-2 text-xs text-slate-700">
        <strong>Prevalence (%)</strong>
        {scale.map(([v,label])=><span key={v} className="inline-flex gap-1.5 items-center"><span className="rounded-sm size-3" style={{background:prevalenceColor(v)}}/>{label}</span>)}
      </div>
    </div>
  </>;
}

function ModelGuide({data}) {
  const [domain,setDomain]=useState(null);
  const [chosen,choose]=useState(null);
  const [all,showAll]=useState(false);
  const nat=data.national;
  const home=data.features_15.filter(f=>!f.is_geographic).sort((a,b)=>b.weight_share_home_pct-a.weight_share_home_pct);
  const rows=home.filter(f=>!domain||f.domain===domain);
  const upper=Math.max(5,Math.ceil((home[0]?.weight_share_home_pct||0)/5)*5);
  const filter=d=>{setDomain(d);choose(null);showAll(false)};
  return <div className="space-y-5">
    <section className="bg-white rounded-2xl border border-slate-200 p-5 space-y-4">
      <h3 className="text-lg font-bold text-slate-900">What information does the model use?</h3>
      <div className="grid sm:grid-cols-2 gap-3">
        {[[MapPin,"Geography",nat.geo_weight_share_pct,"Division, district and urban or rural residence","#be123c"],[House,"Household and child",nat.home_weight_share_pct,"Housing, water, behaviour and family characteristics","#0f766e"]].map(([Icon,label,pct,desc,ink])=>
          <div key={label} className="rounded-xl p-4" style={{background:ink+"0e",borderLeft:"4px solid "+ink}}>
            <div className="flex items-center gap-2 text-sm font-bold" style={{color:ink}}><Icon size={18}/>{label}</div>
            <strong className="block text-3xl mt-2" style={{color:ink}}>{pct.toFixed(1)}%</strong>
            <p className="text-sm text-slate-700 mt-1">{desc}</p>
          </div>)}
      </div>
      <p className="text-sm text-slate-600">These shares summarize how much each group contributes to variation in the model score. They cannot tell us what caused exposure or how accurate the model is.</p>
    </section>
    <div className="grid lg:grid-cols-5 gap-5 items-start">
      <section className="lg:col-span-2 rounded-2xl p-5 bg-white border border-slate-200">
        <h3 className="font-bold text-slate-900">Inside the household share</h3>
        <p className="text-xs text-slate-600 mt-1">The {home.length} household and child factors total 100% here. Select a group to filter the ranking.</p>
        <DomainDonutChart slices={data.domain_shares_household} activeDomain={domain} onSelectDomain={filter} scopeLabel="Factors" totalCount={home.length}/>
      </section>
      <section className="lg:col-span-3 rounded-2xl p-5 bg-white border border-slate-200">
        <h3 className="font-bold text-slate-900">{domain||"Which household factors carry the most weight?"}</h3>
        <p className="text-xs text-slate-600 mt-1 mb-3">Share of household weight · 0–{upper}% scale. Select a bar for details.</p>
        {domain&&<button type="button" onClick={()=>filter(null)} className="text-sm text-teal-800 underline cursor-pointer">Clear group filter</button>}
        {(all?rows:rows.slice(0,5)).map(f=>{
          const open=chosen===f.factor;
          const weight=f.weight_share_home_pct;
          return <div key={f.factor} className="border-b border-slate-100">
            <button type="button" aria-expanded={open} onClick={()=>choose(open?null:f.factor)} className="w-full text-left py-3 px-1 rounded-lg hover:bg-slate-50 cursor-pointer">
              <span className="flex items-center gap-2 text-sm text-slate-800 font-semibold">
                <span className="flex-1">{f.factor}</span><span>{weight.toFixed(1)}%</span><span aria-hidden="true">{open?"−":"+"}</span>
              </span>
              <span className="block mt-2 bg-slate-100 rounded-full h-2.5"><span className="block rounded-full h-full" style={{width:100*weight/upper+"%",background:f.color}}/></span>
            </button>
            {open&&<div className="p-4 mb-3 rounded-xl bg-slate-50 text-sm leading-relaxed text-slate-700 space-y-2" style={{borderLeft:"3px solid "+f.color}}>
              <p><strong>{f.factor}</strong> accounts for {weight.toFixed(1)}% of household weight and {f.weight_share_all_pct.toFixed(1)}% of total model weight.</p>
              <p>{f.prevalence_spread_pp>0?"In the survey, the highest and lowest weighted rates across groups for this factor differed by "+f.prevalence_spread_pp.toFixed(1)+" percentage points.":"The summary does not show a measurable gap for this factor."} This comparison does not isolate the effect of changing one condition.</p>
              <details><summary className="cursor-pointer font-semibold">Statistical details</summary>
                <p className="text-xs mt-2">{Number.isFinite(f.signed_r)?"Weighted correlation (r) = "+f.signed_r.toFixed(3):"Weighted Cramér’s V = "+f.data_assoc.toFixed(3)}. This measures the unadjusted survey association. The gap includes groups with at least 20 observations.</p>
                <p className="text-xs mt-2">Model weight uses each factor’s estimated standard deviation on the log-odds scale ({f.log_odds_sd.toFixed(4)}), divided by the sum across the relevant factors.</p>
              </details>
            </div>}
          </div>;
        })}
        {rows.length>5&&<button type="button" onClick={()=>{showAll(!all);choose(null)}} className="mt-4 text-sm font-bold text-teal-800 cursor-pointer underline">{all?"Show top five":"Show all "+rows.length+" factors"}</button>}
      </section>
    </div>
    <section className="bg-white rounded-2xl p-5 border border-slate-200 space-y-4">
      <h3 className="font-bold text-slate-900">How often was elevated blood lead observed in each predicted group?</h3>
      <p className="text-sm text-slate-600">Each child was scored by a model trained on other survey folds. Bars show weighted prevalence on a 0–100% scale. The marker shows the national rate of {nat.weighted_pct_5.toFixed(1)}%.</p>
      {data.risk_tiers.map(t=><div key={t.tier} className="grid grid-cols-[5rem_1fr_4rem] items-center gap-3 text-sm text-slate-800">
        <strong>{t.tier}<span className="block text-xs font-normal">n = {t.n_children.toLocaleString()}</span></strong>
        <RateBar pct={t.observed_weighted_pct} reference={nat.weighted_pct_5}/>
        <strong className="text-right">{t.observed_weighted_pct.toFixed(1)}%</strong>
      </div>)}
      <p className="text-xs text-slate-600">These rates describe groups. They cannot confirm an individual child’s blood lead level.</p>
    </section>
  </div>;
}

const residence = [["Urban", 49.932, 2640], ["Rural", 33.79, 7982]];

const wealth = [["Poorest", 30.24, null, "27.91–32.56"], ["Second", 30.55, null, "28.10–32.99"], ["Middle", 36.72, null, "34.03–39.41"], ["Fourth", 47.3, null, "44.36–50.24"], ["Richest", 51.88, null, "48.51–55.24"]];

function comparison(rate, base) {
  const gap = rate - base;
  if (Math.abs(gap) < 0.05) return "Near the national estimate";
  return Math.abs(gap).toFixed(1) + " percentage points " + (gap > 0 ? "above" : "below") + " the national estimate";
}

function RateBar({pct, reference}) {
  return (
    <span aria-hidden="true" className="block relative rounded-full h-2.5 bg-slate-100">
      <span className="block rounded-full bg-teal-600 h-full" style={{width: pct + "%", background:prevalenceColor(pct)}}/>
      {reference != null && <span className="absolute -top-1 -bottom-1 border-l-2 border-slate-900" style={{left: reference + "%"}}/>}
    </span>
  );
}

function NationalChart({title, rows, digits, children}) {
  return (
    <article className="rounded-2xl bg-white shadow-xs border border-slate-200 p-5 flex flex-col">
      <h3 className="text-base font-bold text-slate-900">{title}</h3>
      <p className="mt-1 text-xs text-slate-500">Weighted prevalence · 0–100% scale</p>
      <div className="my-5 flex-1 flex flex-col justify-center gap-4">
        {rows.map(([name, rate, n, ci]) => (
          <div key={name} className="grid grid-cols-[5rem_1fr_4.5rem] items-center gap-2 text-xs">
            <span className="font-semibold text-slate-800">{name}{n && <span className="block text-[11px] font-normal text-slate-500">n = {n.toLocaleString()}</span>}</span>
            <RateBar pct={rate}/>
            <strong className="text-sm text-right tabular-nums text-slate-900">{rate.toFixed(digits)}%</strong>
            {ci && <span className="col-span-3 text-right text-[11px] text-slate-500">95% CI {ci}%</span>}
          </div>
        ))}
      </div>
      <p className="border-t border-slate-100 pt-4 text-sm leading-relaxed text-slate-700">{children}</p>
    </article>
  );
}

function summarizeAreas(districts, focus, national, local) {
  const rows = districts.filter(d => (!focus || String(d.division_code) === String(focus.code))
    && Number.isFinite(d.weighted_pct)).sort((a,b) => a.weighted_pct - b.weighted_pct);
  if (!rows.length) return null;
  const reference = local && focus ? focus.weighted_pct : national;
  const mid = Math.floor(rows.length / 2);
  const median = (rows[mid].weighted_pct + rows[Math.floor((rows.length-1)/2)].weighted_pct)/2;
  const above = rows.filter(d => d.weighted_pct > reference).length;
  return {rows, reference, above, median, low: rows[0], high: rows.at(-1)};
}

function AreaComparison({districts, focus, national}) {
  const [local, setLocal] = useState(false);
  const stats = summarizeAreas(districts, focus, national, local);
  if (!stats) return <p role="status">No area estimates are available for this selection.</p>;
  const {rows, reference, above, median, low, high} = stats;
  return (
    <section className="rounded-2xl bg-white border border-slate-200 shadow-xs p-5 sm:p-6 space-y-4">
      <div className="flex flex-wrap justify-between gap-3">
        <div>
          <h2 className="text-base font-bold text-slate-900">How much do areas vary across {focus ? focus.name + " division" : "Bangladesh"}?</h2>
          <p className="text-xs text-slate-600 mt-1">Includes every district and city corporation in the selected map region, regardless of search or list filters.</p>
        </div>
        {focus && <div className="flex gap-1 items-center" role="group" aria-label="Comparison rate">
          {["National", "Division"].map((label,i) =>
            <button type="button" key={label} aria-pressed={local === Boolean(i)} onClick={() => setLocal(Boolean(i))}
              className="cursor-pointer rounded-lg px-3 py-2 text-xs font-semibold text-slate-700 border border-slate-200 aria-pressed:bg-teal-700 aria-pressed:text-white">{label}</button>)}
        </div>}
      </div>
      <div className="grid sm:grid-cols-3 gap-4 tabular-nums" aria-live="polite">
        <div><strong className="text-2xl text-teal-800">{above} of {rows.length}</strong>
          <p className="text-xs text-slate-600">Areas above the {local && focus ? "division" : "national"} estimate ({reference.toFixed(2)}%)</p></div>
        <div><strong className="text-2xl text-slate-900">{median.toFixed(1)}%</strong>
          <p className="text-xs text-slate-600">Median area prevalence · each area counts once</p></div>
        <div><strong className="text-2xl text-slate-900">{(high.weighted_pct-low.weighted_pct).toFixed(1)}</strong>
          <p className="text-xs text-slate-600">Percentage points between highest and lowest</p></div>
      </div>
      <div className="relative h-16 mx-2" aria-hidden="true">
        <div className="absolute h-1 top-6 w-full bg-slate-100 rounded-full"/>
        <div className="absolute h-1 top-6 bg-teal-600" style={{left: low.weighted_pct+"%",width:(high.weighted_pct-low.weighted_pct)+"%"}}/>
        {rows.map(d => <span key={d.code} title={d.name+" · "+d.weighted_pct+"%"} className="absolute top-5 h-3 w-3 bg-teal-700 rounded-full -translate-x-1/2 opacity-95" style={{left:d.weighted_pct+"%",background:prevalenceColor(d.weighted_pct),boxShadow:"0 0 0 1px white"}}/>)}
        <span className="absolute top-2 h-9 border-l-2 border-dashed border-slate-900" style={{left:reference+"%"}}/>
        <div className="absolute bottom-0 w-full flex justify-between text-[11px] text-slate-500">{[0,25,50,75,100].map(n=><span key={n}>{n}%</span>)}</div>
      </div>
      <div className="flex flex-wrap gap-3 justify-between text-xs text-slate-700">
        {[low,high].map((d,i)=><span key={i}>{i ? "Highest" : "Lowest"} · <strong>{d.name} {d.weighted_pct.toFixed(1)}%</strong> (n = {d.n})</span>)}
      </div>
      <p className="text-xs text-slate-500">Each dot represents one weighted area estimate. Dots may overlap. The dashed line marks the comparison rate. Counts use the reported rounded estimates. Small samples make rankings less certain.</p>
    </section>
  );
}

// Weighted population shares from the two Urban/Rural rows in the EDA reference CSV.
function residenceShares() {
  const population = {Urban:29.269, Rural:70.731};
  const contributions = residence.map(([name,rate]) => population[name]*rate/100);
  const total = contributions.reduce((sum,n)=>sum+n,0);
  return residence.map(([name],i)=>({name,population:population[name],share:100*contributions[i]/total}));
}

function ResidenceImpact() {
  const groups = residenceShares();
  return (
    <article className="rounded-2xl bg-white border border-slate-200 p-5 sm:p-6 space-y-4">
      <h3 className="text-base font-bold text-slate-900">Where do children with elevated blood lead live?</h3>
      <p className="text-sm text-slate-700">Urban prevalence is higher, yet rural children account for an estimated <strong>{groups[1].share.toFixed(1)}%</strong> of children with elevated blood lead nationwide. More children live in rural areas.</p>
      {[[ "population","All children aged 12–59 months"],["share","Children with blood lead ≥5 µg/dL"]].map(([field,label])=>
        <div key={field}>
          <p className="text-xs font-semibold text-slate-700 mb-2">{label}</p>
          <div className="flex h-3 rounded-full overflow-hidden" aria-hidden="true">
            {groups.map(g=><span key={g.name} className={g.name==="Urban"?"bg-slate-500":"bg-teal-600"} style={{width:g[field]+"%",background:g.name==="Urban"?urbanInk:ruralInk}}/>)}
          </div>
          <div className="flex justify-between text-xs tabular-nums text-slate-700 mt-1">
            {groups.map(g=><span key={g.name}>{g.name} {g[field].toFixed(1)}%</span>)}
          </div>
        </div>)}
      <details className="text-xs text-slate-600">
        <summary className="cursor-pointer font-semibold">How the shares were estimated</summary>
        <p className="mt-2">For each group we multiplied its weighted population share by its weighted prevalence, then divided by the sum for both groups. The two rows have different denominators. Both use rounded MICS 2025 survey estimates.</p>
      </details>
    </article>
  );
}

const prevalenceByWealth = [
  {
    "name": "Poorest",
    "urban": {
      "n": 419,
      "cases": 107,
      "rate": 26.8844449159477,
      "lo": 20.7069716690791,
      "hi": 33.0619181628163
    },
    "rural": {
      "n": 2404,
      "cases": 659,
      "rate": 30.8704239748205,
      "lo": 28.3766542535773,
      "hi": 33.3641936960638
    }
  },
  {
    "name": "Second",
    "urban": {
      "n": 435,
      "cases": 149,
      "rate": 38.6469874800981,
      "lo": 32.1387059141057,
      "hi": 45.1552690460906
    },
    "rural": {
      "n": 2071,
      "cases": 539,
      "rate": 28.8204984842616,
      "lo": 26.2233568029479,
      "hi": 31.4176401655752
    }
  },
  {
    "name": "Middle",
    "urban": {
      "n": 474,
      "cases": 181,
      "rate": 44.11831633482,
      "lo": 37.8999352662841,
      "hi": 50.3366974033559
    },
    "rural": {
      "n": 1670,
      "cases": 482,
      "rate": 34.4246043609448,
      "lo": 31.5024505170911,
      "hi": 37.3467582047984
    }
  },
  {
    "name": "Fourth",
    "urban": {
      "n": 614,
      "cases": 318,
      "rate": 63.5814549431111,
      "lo": 58.8659370618617,
      "hi": 68.2969728243605
    },
    "rural": {
      "n": 1246,
      "cases": 375,
      "rate": 36.7825702641541,
      "lo": 33.3205722574637,
      "hi": 40.2445682708446
    }
  },
  {
    "name": "Richest",
    "urban": {
      "n": 698,
      "cases": 325,
      "rate": 54.8353098558846,
      "lo": 50.4379035452587,
      "hi": 59.2327161665106
    },
    "rural": {
      "n": 591,
      "cases": 232,
      "rate": 47.8360888799208,
      "lo": 42.5782093173235,
      "hi": 53.0939684425181
    }
  }
];
const wealthStudies = [
  {
    "n": 10308,
    "p": "0.01129",
    "contrasts": {
      "Second": {
        "groups": [
          [
            "Rural",
            0.845691657047195,
            0.709006961461981,
            1.00872687811766
          ],
          [
            "Urban",
            1.55754501962406,
            0.981348154849649,
            2.47205487284723
          ]
        ],
        "ratio": "1.842 (1.123\u20133.021)",
        "bh": "0.0313"
      },
      "Middle": {
        "groups": [
          [
            "Rural",
            0.947356937083982,
            0.785499516600501,
            1.14256615984348
          ],
          [
            "Urban",
            1.44764777400243,
            0.936350907256857,
            2.23813963475907
          ]
        ],
        "ratio": "1.528 (0.951\u20132.456)",
        "bh": "0.106"
      },
      "Fourth": {
        "groups": [
          [
            "Rural",
            0.776386091063998,
            0.628993766273682,
            0.958316909829852
          ],
          [
            "Urban",
            1.68561499606418,
            1.09444316955519,
            2.59611279415376
          ]
        ],
        "ratio": "2.171 (1.343\u20133.510)",
        "bh": "0.00628"
      },
      "Richest": {
        "groups": [
          [
            "Rural",
            0.913023129722048,
            0.693894126482809,
            1.20135219998594
          ],
          [
            "Urban",
            1.15525709305438,
            0.750176978340435,
            1.77907212509366
          ]
        ],
        "ratio": "1.265 (0.767\u20132.088)",
        "bh": "0.357"
      }
    }
  },
  {
    "n": 10622,
    "p": "8.171e-05",
    "contrasts": {
      "Second": {
        "groups": [
          [
            "Rural",
            0.845751524924881,
            0.70899204798376,
            1.0088909233142
          ],
          [
            "Urban",
            1.61763070750222,
            1.0211733090963,
            2.56247307146114
          ]
        ],
        "ratio": "1.913 (1.168\u20133.132)",
        "bh": "0.02"
      },
      "Middle": {
        "groups": [
          [
            "Rural",
            0.947178028589769,
            0.785477758824244,
            1.14216629021566
          ],
          [
            "Urban",
            1.51149716679426,
            0.984269585222152,
            2.32113611913694
          ]
        ],
        "ratio": "1.596 (0.999\u20132.549)",
        "bh": "0.0672"
      },
      "Fourth": {
        "groups": [
          [
            "Rural",
            0.776052599881228,
            0.628674951356789,
            0.957979376278055
          ],
          [
            "Urban",
            1.97217397407499,
            1.28807036904501,
            3.01961001315669
          ]
        ],
        "ratio": "2.541 (1.580\u20134.087)",
        "bh": "0.000485"
      },
      "Richest": {
        "groups": [
          [
            "Rural",
            0.911822577528949,
            0.69307240589112,
            1.19961551754832
          ],
          [
            "Urban",
            0.989923572011833,
            0.646408385560506,
            1.51599004640843
          ]
        ],
        "ratio": "1.086 (0.661\u20131.783)",
        "bh": "0.745"
      }
    }
  }
];
function WealthComparison() {
  const [selected, setSelected] = useState("Fourth");
  const active = prevalenceByWealth.find(row => row.name === selected);
  return (
    <div className="space-y-3">
      <p className="text-sm text-slate-700">The widest observed gap is in the fourth quintile. Urban prevalence peaks there, then falls in the richest group. Rural prevalence is highest in the richest group.</p>
      <div className="flex flex-wrap gap-x-5 gap-y-1 text-xs font-semibold text-slate-700">
        <span>● Urban</span><span>◆ Rural</span><span>Gap = urban minus rural, in percentage points</span>
      </div>
      <div className="text-xs tabular-nums text-slate-800">
        <div className="hidden md:grid grid-cols-[6rem_1fr_5rem_5rem_6rem] gap-4 px-3 pb-2 text-right font-semibold">
          <span className="text-left">Quintile</span>
          <div className="flex justify-between text-slate-500">{[0,20,40,60,80].map(v=><span key={v}>{v}%</span>)}</div>
          <span>Urban</span><span>Rural</span><span>Gap (pp)</span>
        </div>
        {prevalenceByWealth.map(({name,urban,rural})=>{
          const gap=urban.rate-rural.rate;
          return (
            <button type="button" key={name} onClick={()=>setSelected(name)} aria-pressed={selected===name}
              className="grid w-full items-center grid-cols-3 md:grid-cols-[6rem_1fr_5rem_5rem_6rem] gap-x-2 md:gap-x-4 gap-y-2 my-1 p-3 rounded-lg text-right cursor-pointer hover:bg-slate-50 aria-pressed:ring-2 aria-pressed:ring-inset aria-pressed:ring-teal-600">
              <strong className="text-left col-span-3 md:col-span-1">{name}</strong>
              <span aria-hidden="true" className="relative block h-4 col-span-3 md:col-span-1">
                {[0,20,40,60,80].map(v=><span key={v} className="absolute inset-y-0 border-l border-slate-200" style={{left:v*1.25+"%"}}/>)}
                <span className="absolute top-1/2 -translate-y-1/2 h-1 bg-slate-400" style={{left:Math.min(urban.rate,rural.rate)*1.25+"%",width:Math.abs(gap)*1.25+"%"}}/>
                <span className="absolute top-1/2 -translate-y-1/2 -translate-x-1/2 size-3 bg-teal-700 rounded-full" style={{left:urban.rate*1.25+"%",background:prevalenceColor(urban.rate),boxShadow:"0 0 0 1px white"}}/>
                <span className="absolute top-1/2 -translate-y-1/2 -translate-x-1/2 size-2.5 rotate-45 bg-slate-500" style={{left:rural.rate*1.25+"%",background:prevalenceColor(rural.rate),boxShadow:"0 0 0 1px white"}}/>
              </span>
              <span><span className="md:sr-only">Urban </span>{urban.rate.toFixed(2)}%</span>
              <span><span className="md:sr-only">Rural </span>{rural.rate.toFixed(2)}%</span>
              <strong><span className="md:sr-only">Gap </span>{gap>0?"+":""}{gap.toFixed(2)}</strong>
            </button>
          );
        })}
      </div>
      <p className="text-xs text-slate-500">Shared national wealth groups · 0–80% scale · Select a row for sample sizes and 95% confidence intervals.</p>
      <div aria-live="polite" className="grid gap-3 sm:grid-cols-2 border-y border-slate-200 py-3 text-sm text-slate-700">
        {["Urban","Rural"].map(label=>{
          const row = active[label.toLowerCase()];
          return <div key={label}><strong>{active.name} · {label}</strong>
            <p className="tabular-nums">{row.rate.toFixed(2)}% (95% CI {row.lo.toFixed(2)}–{row.hi.toFixed(2)}%)</p>
            <p className="text-xs text-slate-500">{row.cases.toLocaleString()} of {row.n.toLocaleString()} children in the unweighted sample</p>
          </div>;
        })}
      </div>
      <p className="text-xs text-slate-600">Weighted prevalence of blood lead ≥5 µg/dL across all 67 units. Intervals describe individual estimates. The report does not give intervals for the gaps. The adjusted comparisons below use a different measure.</p>
    </div>
  );
}

function WealthStudy() {
  const [expanded, setExpanded] = useState(false);
  const [contrast, setContrast] = useState("Fourth");
  const population = wealthStudies[Number(expanded)];
  const study = population.contrasts[contrast];
  // Equal distances represent equal ratios. Limits cover all subgroup intervals.
  const position = v => (Math.log2(v) + 1) * 100 / 3;
  return (
    <section className="rounded-2xl border border-slate-200 bg-white p-5 sm:p-6 space-y-4">
      <p className="text-xs font-bold tracking-wide text-teal-800">F-05 · Exploratory survey analysis · 13 December 2026</p>
      <h3 className="text-lg font-bold text-slate-900">Does the wealth pattern differ between rural and urban areas?</h3>
      <WealthComparison/>
      <h4 className="text-base font-bold text-slate-900">How does each group compare with the poorest after adjustment?</h4>
      <p className="text-sm text-slate-700">Within each setting, the poorest group is the reference. In the primary analysis, the fourth quintile had lower estimated odds in rural areas and higher estimated odds in urban areas.</p>
      <label className="block text-sm text-slate-700">Wealth group
        <select className="ml-2 rounded-lg border border-slate-300 bg-white p-2 text-slate-900" value={contrast} onChange={e=>setContrast(e.target.value)}>
          {Object.keys(population.contrasts).map(name=><option key={name} value={name}>{name}</option>)}
        </select>
      </label>
      <div role="group" aria-label="Analysis population" className="flex flex-wrap gap-2">
        {["64 matched districts · Primary","67 geographic units · Sensitivity"].map((label,i) =>
          <button type="button" key={i} aria-pressed={expanded === Boolean(i)} onClick={()=>setExpanded(Boolean(i))}
            className="rounded-lg px-3 py-2 text-xs font-semibold cursor-pointer text-slate-700 border border-slate-200 aria-pressed:bg-teal-700 aria-pressed:text-white">{label}</button>)}
      </div>
      <div aria-live="polite" className="space-y-3">
        <h4 className="text-sm font-semibold text-slate-900">{contrast} versus poorest · {population.n.toLocaleString("en-US")} children</h4>
        <p className="text-xs text-slate-600">Adjusted odds ratios with 95% confidence intervals. The dashed line at 1 marks equal odds.</p>
        <div className="grid grid-cols-[4rem_1fr] sm:grid-cols-[5rem_1fr_13rem] items-center gap-x-3 gap-y-2 text-sm text-slate-800">
          {study.groups.map(([label,or,lo,hi])=>
            <div key={label} className="contents">
              <span className="font-semibold">{label}</span>
              <div className="relative h-8" aria-hidden="true">
                <span className="absolute inset-y-0 border-l border-dashed border-slate-500" style={{background:label==="Urban"?urbanInk:ruralInk,left:position(1)+"%"}}/>
                <span className="absolute top-1/2 -translate-y-1/2 h-1 bg-teal-600 rounded-full" style={{background:label==="Urban"?urbanInk:ruralInk,left:position(lo)+"%",width:(position(hi)-position(lo))+"%"}}/>
                <span className="absolute top-1/2 -translate-y-1/2 -translate-x-1/2 w-3 h-3 rounded-full bg-teal-800 ring-2 ring-white" style={{background:label==="Urban"?urbanInk:ruralInk,left:position(or)+"%"}}/>
              </div>
              <span className="col-start-2 sm:col-start-3 text-xs sm:text-right tabular-nums"><strong>{or.toFixed(3)}</strong> ({lo.toFixed(3)}–{hi.toFixed(3)})</span>
            </div>)}
          <div aria-hidden="true" className="col-start-2 flex justify-between text-xs text-slate-500"><span>0.5</span><span>1</span><span>2</span><span>4</span></div>
        </div>
        <p className="text-sm text-slate-700">Urban-to-rural ratio of odds ratios <strong>{study.ratio}</strong> (95% CI). This compares the wealth associations across settings. It does not measure how common elevated blood lead is in either group.</p>
        <p className="text-xs text-slate-600">Overall wealth × residence interaction p = {population.p}. {contrast} versus poorest interaction p = {study.bh} after Benjamini–Hochberg correction across four contrasts in this analysis.</p>
      </div>
      <details className="border-t border-slate-200 pt-3 text-sm text-slate-700">
        <summary className="font-semibold cursor-pointer">How does this fit the national wealth chart?</summary>
        <div className="mt-3 space-y-2">
          <p>The chart above shows unadjusted survey-weighted percentages. In the national adjusted model the richest-versus-poorest odds ratio was 0.790 (95% CI 0.631–0.989). The trend across all five groups was inconclusive (p = 0.155). The adjusted plot compares the selected group with the poorest within each residential setting.</p>
          <p>Models accounted for district, residence, age and sex, with survey weights, sampling units and strata. Wealth reflects relative household assets. This cross-sectional study cannot establish why exposure differs.</p>
          <p className="text-xs">Source: LeadSight F-05, wealth_urban_rural_prevalence.csv, wealth_area_simple_effects.csv and wealth_interaction_results.csv. The plotted scale is logarithmic. Map selections do not change these archived analyses.</p>
        </div>
      </details>
    </section>
  );
}

const householdProfiles = [{"title":"Battery melting","nearby":true,"rows":[{"name":"Yes","Urban":{"n":275,"pct":62.78161,"share":11.764963},"Rural":{"n":446,"pct":49.989079,"share":6.380784}},{"name":"No","Urban":{"n":2147,"pct":45.886582,"share":77.843898},"Rural":{"n":7158,"pct":32.138699,"share":88.298796}},{"name":"Not sure","Urban":{"n":218,"pct":65.693321,"share":10.391139},"Rural":{"n":378,"pct":41.765429,"share":5.32042}}]},{"title":"Battery manufacturing","nearby":true,"rows":[{"name":"Yes","Urban":{"n":276,"pct":63.022302,"share":13.015491},"Rural":{"n":417,"pct":45.037656,"share":6.199615}},{"name":"No","Urban":{"n":2159,"pct":45.860089,"share":77.615383},"Rural":{"n":7264,"pct":32.617686,"share":89.232465}},{"name":"Not sure","Urban":{"n":205,"pct":65.483974,"share":9.369127},"Rural":{"n":301,"pct":41.422553,"share":4.56792}}]},{"title":"Battery breaking","nearby":true,"rows":[{"name":"Yes","Urban":{"n":703,"pct":56.4163,"share":28.612207},"Rural":{"n":1089,"pct":41.789089,"share":13.971183}},{"name":"No","Urban":{"n":1777,"pct":45.409059,"share":64.194279},"Rural":{"n":6551,"pct":31.917918,"share":81.641103}},{"name":"Not sure","Urban":{"n":160,"pct":64.508878,"share":7.193515},"Rural":{"n":342,"pct":43.150155,"share":4.387715}}]},{"title":"Electronic waste","nearby":true,"rows":[{"name":"Yes","Urban":{"n":540,"pct":57.888761,"share":23.915623},"Rural":{"n":1072,"pct":41.866205,"share":14.184684}},{"name":"No","Urban":{"n":1927,"pct":45.862446,"share":68.700654},"Rural":{"n":6579,"pct":31.994729,"share":81.476153}},{"name":"Not sure","Urban":{"n":173,"pct":62.030543,"share":7.383724},"Rural":{"n":331,"pct":41.095768,"share":4.339163}}]},{"title":"Auto repair","nearby":true,"rows":[{"name":"Yes","Urban":{"n":1328,"pct":56.246927,"share":54.886415},"Rural":{"n":2776,"pct":35.046829,"share":34.930948}},{"name":"No","Urban":{"n":1229,"pct":41.512464,"share":41.924479},"Rural":{"n":4949,"pct":32.562341,"share":61.485903}},{"name":"Not sure","Urban":{"n":83,"pct":51.946082,"share":3.189105},"Rural":{"n":257,"pct":42.60041,"share":3.58315}}]},{"title":"Jewellery work","nearby":true,"rows":[{"name":"Yes","Urban":{"n":1456,"pct":54.183726,"share":58.312999},"Rural":{"n":2665,"pct":34.696057,"share":33.929701}},{"name":"No","Urban":{"n":1117,"pct":42.963663,"share":39.335098},"Rural":{"n":5121,"pct":32.791611,"share":63.295628}},{"name":"Not sure","Urban":{"n":67,"pct":61.07682,"share":2.351902},"Rural":{"n":196,"pct":45.481099,"share":2.77467}}]},{"title":"Water source","nearby":false,"rows":[{"name":"Other water source","Urban":{"n":115,"pct":58.894572,"share":3.435642},"Rural":{"n":219,"pct":27.993621,"share":2.094988}},{"name":"Piped dwelling yard","Urban":{"n":796,"pct":67.07609,"share":40.0665},"Rural":{"n":748,"pct":52.829126,"share":12.58629}},{"name":"Piped shared public","Urban":{"n":114,"pct":58.245095,"share":4.137728},"Rural":{"n":173,"pct":37.501428,"share":2.231275}},{"name":"Tubewell deep","Urban":{"n":550,"pct":40.920127,"share":17.192788},"Rural":{"n":2083,"pct":38.090022,"share":22.566746}},{"name":"Tubewell shallow","Urban":{"n":1065,"pct":32.952843,"share":35.167343},"Rural":{"n":4759,"pct":28.290728,"share":60.520701}}]},{"title":"Interior paint","nearby":false,"rows":[{"name":"Good paint","Urban":{"n":1047,"pct":55.121355,"share":44.849705},"Rural":{"n":2045,"pct":39.81333,"share":28.209695}},{"name":"No paint","Urban":{"n":1218,"pct":41.201038,"share":39.422638},"Rural":{"n":5069,"pct":30.641884,"share":59.808077}},{"name":"Peeling paint","Urban":{"n":375,"pct":57.021339,"share":15.727657},"Rural":{"n":868,"pct":35.321772,"share":11.982227}}]},{"title":"Floor material","nearby":false,"rows":[{"name":"Finished cement","Urban":{"n":1403,"pct":54.774995,"share":57.573205},"Rural":{"n":2918,"pct":36.549121,"share":39.463534}},{"name":"Finished tiles other","Urban":{"n":341,"pct":56.786084,"share":15.585056},"Rural":{"n":332,"pct":50.383069,"share":5.309631}},{"name":"Natural earth dung","Urban":{"n":877,"pct":34.68694,"share":26.214277},"Rural":{"n":4660,"pct":30.010012,"share":54.519832}},{"name":"Rudimentary other","Urban":null,"Rural":{"n":72,"pct":46.638779,"share":0.707003}}]},{"title":"Wall material","nearby":false,"rows":[{"name":"Bricks","Urban":{"n":209,"pct":43.53749,"share":7.020028},"Rural":{"n":839,"pct":18.555333,"share":8.811583}},{"name":"Cement concrete","Urban":{"n":1236,"pct":56.439694,"share":54.217206},"Rural":{"n":2107,"pct":38.188333,"share":28.857338}},{"name":"Natural mud bamboo","Urban":{"n":199,"pct":26.320973,"share":4.686763},"Rural":{"n":841,"pct":22.931916,"share":8.876557}},{"name":"Other wood","Urban":null,"Rural":{"n":73,"pct":23.167564,"share":0.64945}},{"name":"Tin","Urban":{"n":971,"pct":44.466445,"share":33.624477},"Rural":{"n":4122,"pct":35.884231,"share":52.805072}}]}];
const householdTests = [["Battery factor", 0.7055, 0.606], ["Electronic waste", 0.7055, 0.606], ["Paint", 0.7055, 0.3597], ["Wall", 0.7055, 0.5575], ["Maternal education", 0.7055, 0.034], ["Water", 0.8271, 0.606]];
function HouseholdExplorer() {
  const [index,setIndex] = useState(0);
  const [share,setShare] = useState(false);
  const profile = householdProfiles[index];
  const areas = ["Urban","Rural"];
  const field = share ? "share" : "pct";
  return (
    <section className="space-y-4">
      <div className="rounded-2xl bg-white border border-slate-200 p-5 sm:p-6 space-y-4">
        <p className="text-xs font-bold text-teal-800">Bangladesh MICS 2025 · Ages 12–59 months · National survey profiles</p>
        <h2 className="text-xl font-bold text-slate-900">Household conditions and elevated blood lead</h2>
        <p className="text-sm text-slate-700">Explore reported conditions in urban and rural households. Location, wealth and other factors may explain some of these differences. These data cannot identify the source of a child’s exposure.</p>
        <div className="flex flex-wrap items-end justify-between gap-3">
          <label className="text-xs font-semibold text-slate-600 max-w-full">Reported condition
            <select className="block mt-1 w-full rounded-lg border border-slate-300 bg-white text-sm text-slate-900 p-2" value={index} onChange={e=>setIndex(Number(e.target.value))}>
              {householdProfiles.map((p,i)=><option key={p.title} value={i}>{p.nearby?"Nearby activity · ":"Housing · "}{p.title}</option>)}
            </select>
          </label>
          <div role="group" aria-label="Measure" className="flex flex-wrap gap-2">
            {["Elevated blood lead","Population share"].map((text,i)=>
              <button type="button" key={text} onClick={()=>setShare(Boolean(i))} aria-pressed={share===Boolean(i)}
                style={share===Boolean(i)?{background:"#115e59",color:"white"}:{}}
                className="cursor-pointer rounded-lg border border-slate-200 text-slate-700 px-3 py-2 text-xs font-semibold">{text}</button>)}
          </div>
        </div>
        <div aria-live="polite" className="space-y-3">
          <h3 className="font-bold text-slate-900">{profile.nearby ? "Nearby activity · " : ""}{profile.title}</h3>
          <p className="text-xs text-slate-600">{share ? "Weighted share of all urban or all rural children in each category." : "Weighted percentage of children with blood lead ≥5 µg/dL within each category and setting."} Bars run from 0 to 100%. Sample counts are unweighted.</p>
          {profile.nearby && !share && <div className="grid sm:grid-cols-2 gap-3">
            {areas.map(area=>{
              const [yes,no] = profile.rows;
              const diff=yes[area].pct-no[area].pct;
              return <div key={area} className="rounded-xl bg-slate-50 p-4 text-sm text-slate-700" style={{borderTop:"4px solid "+(area==="Urban"?urbanInk:ruralInk)}}>
                <span className="block text-xs font-semibold">{area} · Yes minus No</span>
                <strong className="block my-1 text-xl text-teal-800 tabular-nums">{diff>0?"+":""}{diff.toFixed(2)} percentage points</strong>
                {yes[area].pct.toFixed(2)}% versus {no[area].pct.toFixed(2)}%
              </div>;
            })}
          </div>}
          {profile.rows.map(row=>
            <div key={row.name} className="grid sm:grid-cols-[9rem_1fr] items-center gap-2 sm:gap-4 border-t border-slate-100 pt-3">
              <h4 className="text-sm font-semibold text-slate-800">{row.name}</h4>
              <div className="space-y-2">{areas.map(area=>{
                const v=row[area];
                return <div key={area} className="grid grid-cols-[3rem_1fr_4rem] sm:grid-cols-[3rem_1fr_5rem_5rem] gap-2 items-center text-xs text-slate-700 tabular-nums">
                  <span>{area}</span>
                  {v ? <>
                    <span aria-hidden="true" className="h-2.5 bg-slate-100 rounded-full"><span className={"block h-full rounded-full "+(area==="Urban"?"bg-teal-600":"bg-slate-500")} style={{width:v[field]+"%",background:share?(area==="Urban"?urbanInk:ruralInk):prevalenceColor(v.pct)}}/></span>
                    <strong className="text-right">{v[field].toFixed(2)}%</strong>
                    <span className="col-span-3 sm:col-span-1 text-right text-slate-500">n = {v.n.toLocaleString()}</span>
                  </> : <span className="col-span-2 text-slate-500">Unavailable in the summary</span>}
                </div>;
              })}</div>
            </div>)}
        </div>
        <p className="text-xs text-slate-500">Source: urban_rural_feature_prevalence.csv. These fixed estimates are independent of map filters. Missing categories can leave shares below 100%. The profile table supplies no confidence intervals.</p>
      </div>
      <details className="rounded-2xl bg-white border border-slate-200 p-5 text-sm text-slate-700">
        <summary className="font-semibold cursor-pointer">Do household associations differ between urban and rural areas?</summary>
        <p className="mt-3">The primary analysis found insufficient evidence of a difference for any of the six factors after multiple-testing correction. Only maternal education crossed the 0.05 threshold in the broader analysis. That finding depends on which areas were included.</p>
        <table className="w-full text-xs text-right tabular-nums my-4">
          <caption className="text-left font-semibold mb-2">F-04 · Adjusted interaction p-values</caption>
          <thead><tr><th className="text-left">Factor</th><th>64 districts<br/>n = 10,305</th><th>67 units<br/>n = 10,619</th></tr></thead>
          <tbody>{householdTests.map(([label,a,b])=><tr key={label} className="border-t border-slate-100">
            <th scope="row" className="text-left font-medium py-2">{label}</th><td>{a.toFixed(4)}</td><td>{b.toFixed(4)}</td>
          </tr>)}</tbody>
        </table>
        <p className="text-xs text-slate-600">Survey-weighted logistic regression with Benjamini–Hochberg correction across six tests per population. These are factor-level tests. They do not test each chart row or each battery activity separately.</p>
      </details>
    </section>
  );
}
