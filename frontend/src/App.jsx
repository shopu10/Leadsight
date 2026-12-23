import { useEffect, useState } from "react";
import {
  ShieldCheck,
  CheckCircle2,
  XCircle,
  BarChart3,
  ClipboardList,
  BookOpen,
  Map,
  FileSpreadsheet,
  Database,
  Activity,
  AlertTriangle,
  RotateCcw,
} from "lucide-react";
import CoverGate from "./components/CoverGate";
import ParentScreener from "./components/ParentScreener";
import BenchmarkDashboard from "./components/BenchmarkDashboard";
import EpidemiologyInsights from "./components/EpidemiologyInsights";
import BatchSurveyScreener from "./components/BatchSurveyScreener";

const NAV_TABS = [
  { id: "screener", label: "Parent Risk Screener", num: "01", icon: ClipboardList },
  { id: "benchmarks", label: "4-Model Benchmark Lab", num: "02", icon: BarChart3 },
  { id: "insights", label: "Spatial Map & Impact", num: "03", icon: Map },
  { id: "batch", label: "Batch Survey Research", num: "04", icon: FileSpreadsheet },
  { id: "methodology", label: "Methodology & Limits", num: "05", icon: BookOpen },
];

export default function App() {
  const [health, setHealth] = useState(null);
  const [error, setError] = useState(null);
  const [activeTab, setActiveTab] = useState("screener");
  const [themeMode, setThemeMode] = useState(() => {
    try {
      const saved = localStorage.getItem("leadsight_theme_mode");
      return (saved === "dark" || saved === "anatomical") ? "dark" : "clinical";
    } catch {
      return "clinical";
    }
  });
  const [showCover, setShowCover] = useState(() => {
    try {
      return sessionStorage.getItem("leadsight_cover_seen") !== "true";
    } catch {
      return true;
    }
  });

  useEffect(() => {
    document.documentElement.dataset.theme = themeMode;
    try {
      localStorage.setItem("leadsight_theme_mode", themeMode);
    } catch {}
  }, [themeMode]);

  useEffect(() => {
    fetch("/health")
      .then((r) => {
        if (!r.ok) throw new Error(`HTTP ${r.status}`);
        return r.json();
      })
      .then(setHealth)
      .catch((err) => setError(err.message));
  }, []);

  const handleEnterDashboard = () => {
    try {
      sessionStorage.setItem("leadsight_cover_seen", "true");
    } catch {}
    setShowCover(false);
  };

  const handleReplayCover = () => {
    try {
      sessionStorage.removeItem("leadsight_cover_seen");
    } catch {}
    setShowCover(true);
  };

  const isDark = themeMode === "dark";

  return (
    <div className="min-h-screen institutional-canvas flex flex-col">
      {showCover && <CoverGate health={health} onEnter={handleEnterDashboard} />}

      {/* Executive Top Header (adapts cleanly between Clinical Navy & Black and Gold) */}
      <header
        className={`sticky top-0 z-30 shadow-sm border-b ${
          isDark
            ? "bg-[#000000] text-[#FFE184] border-[#9E781C]"
            : "bg-[#0B1924] text-white border-slate-800"
        }`}
      >
        <div className="max-w-7xl mx-auto px-4 sm:px-6 h-16 flex items-center justify-between gap-3">
          <div className="flex items-center gap-3.5">
            <div
              className={`w-9 h-9 rounded-xl text-white flex items-center justify-center shadow-sm ring-1 ring-white/15 ${
                isDark
                  ? "bg-gradient-to-br from-[#FFCF40] to-[#806100]"
                  : "bg-gradient-to-br from-teal-500 to-teal-700"
              }`}
            >
              <ShieldCheck className="w-5 h-5" />
            </div>
            <div>
              <div className="flex items-center gap-2">
                <h1 className="text-sm sm:text-base font-bold tracking-tight leading-none">
                  LeadSight Bangladesh
                </h1>
                <span
                  className={`hidden sm:inline-block text-[10px] font-mono font-semibold px-2 py-0.5 rounded-full border ${
                    isDark
                      ? "bg-[#FFCF40]/15 text-[#FFE184] border-[#FFCF40]/30"
                      : "bg-teal-500/15 text-teal-300 border-teal-500/30"
                  }`}
                >
                  MICS 2025
                </span>
              </div>
              <p className={`text-[11px] mt-0.5 ${isDark ? "text-[#DFC275]" : "text-slate-400"}`}>
                Pediatric Lead Exposure Risk Intelligence · Target ≥ 5 µg/dL
              </p>
            </div>
          </div>

          <div className="flex items-center gap-2">
            <div className="hidden lg:flex items-center gap-1.5 text-[11px] text-amber-200/90 bg-amber-500/10 border border-amber-400/20 px-2.5 py-1 rounded-full">
              <AlertTriangle className="w-3 h-3 shrink-0 text-amber-300" />
              <span>Non-Diagnostic Screening Tool</span>
            </div>

            {/* Clean 2-Mode Theme Switcher: Clinical | Dark */}
            <div
              className={`inline-flex items-center p-0.5 rounded-full border text-[11px] font-semibold ${
                isDark
                  ? "bg-[#090805] border-[#D5A629]"
                  : "bg-white/8 border-white/15"
              }`}
              role="group"
              aria-label="Dashboard Theme Mode"
            >
              <button
                type="button"
                aria-pressed={themeMode === "clinical"}
                onClick={() => setThemeMode("clinical")}
                className={`px-2.5 py-1 rounded-full transition cursor-pointer ${
                  !isDark
                    ? "bg-white text-slate-900 shadow-xs"
                    : "text-[#FFE184] hover:text-white"
                }`}
              >
                Clinical
              </button>
              <button
                type="button"
                aria-pressed={themeMode === "dark"}
                onClick={() => setThemeMode("dark")}
                className={`px-2.5 py-1 rounded-full transition cursor-pointer ${
                  isDark
                    ? "bg-[#FFCF40] text-[#0B0902] shadow-xs"
                    : "text-slate-300 hover:text-white"
                }`}
              >
                Dark
              </button>
            </div>

            <button
              type="button"
              onClick={handleReplayCover}
              title="Reopen presentation cover screen"
              className={`flex items-center gap-1.5 text-[11px] font-semibold px-2.5 py-1.5 rounded-full border transition cursor-pointer ${
                isDark
                  ? "bg-[#090805] hover:bg-[#211907] text-[#EDE2D4] border-[#D5A629]"
                  : "bg-white/8 hover:bg-white/15 text-slate-200 border-white/15"
              }`}
            >
              <RotateCcw className={`w-3 h-3 ${isDark ? "text-[#FFCF40]" : "text-teal-300"}`} />
              <span>Cover</span>
            </button>

            <div
              className={`flex items-center gap-2 text-xs px-3 py-1.5 rounded-full border tabular-nums ${
                isDark
                  ? "bg-[#080807] border-[#9E781C]"
                  : "bg-white/5 border-white/10"
              }`}
            >
              {health ? (
                <>
                  <span className="w-2 h-2 rounded-full bg-emerald-400 animate-pulse" />
                  <span className="font-mono text-[11px] text-[#EDE2D4]">
                    n={health.n_children.toLocaleString()} · AUC {health.roc_auc_weighted}
                  </span>
                </>
              ) : error ? (
                <>
                  <XCircle className="w-3.5 h-3.5 text-rose-400" />
                  <span className="font-medium text-rose-300 text-[11px]">API Offline (8000)</span>
                </>
              ) : (
                <span className="text-slate-400 text-[11px]">Connecting…</span>
              )}
            </div>
          </div>
        </div>

        {/* Navigation Rail */}
        <div
          className={`border-b ${
            isDark
              ? "bg-[#080807] border-[#D5A629] text-[#FFE184]"
              : "bg-white border-slate-200/90 text-slate-900"
          }`}
        >
          <div className="max-w-7xl mx-auto px-4 sm:px-6 flex items-center gap-1 overflow-x-auto">
            {NAV_TABS.map(({ id, label, num, icon: Icon }) => {
              const active = activeTab === id;
              return (
                <button
                  key={id}
                  aria-current={active ? "page" : undefined}
                  onClick={() => setActiveTab(id)}
                  className={`relative flex items-center gap-2 px-3.5 py-3 text-xs sm:text-[13px] font-semibold transition cursor-pointer whitespace-nowrap border-b-2 ${
                    active
                      ? isDark
                        ? "border-[#FFCF40] text-[#FFCF40] bg-[#302305]/65"
                        : "border-teal-700 text-teal-800 bg-teal-50/40"
                      : isDark
                        ? "border-transparent text-[#DFC275] hover:text-[#FFE184] hover:bg-[#211907]/50"
                        : "border-transparent text-slate-500 hover:text-slate-900 hover:bg-slate-50/70"
                  }`}
                >
                  <Icon
                    className={`w-3.5 h-3.5 ${
                      active
                        ? isDark
                          ? "text-[#FFCF40]"
                          : "text-teal-700"
                        : isDark
                          ? "text-[#DFC275]"
                          : "text-slate-400"
                    }`}
                  />
                  <span>{label}</span>
                  <span
                    className={`font-mono text-[10px] px-1.5 py-0.5 rounded ${
                      active
                        ? isDark
                          ? "bg-[#FFCF40]/15 text-[#FFCF40]"
                          : "bg-teal-100/80 text-teal-800"
                        : isDark
                          ? "bg-[#141209] text-[#DFC275]"
                          : "bg-slate-100 text-slate-400"
                    }`}
                  >
                    {num}
                  </span>
                </button>
              );
            })}
          </div>
        </div>
      </header>

      <main className="leadsight-main flex-1 max-w-7xl w-full mx-auto px-4 sm:px-6 py-6">
        {activeTab === "screener" && <ParentScreener />}
        {activeTab === "benchmarks" && <BenchmarkDashboard />}
        {activeTab === "insights" && <EpidemiologyInsights />}
        {activeTab === "batch" && <BatchSurveyScreener />}
        {activeTab === "methodology" && (
          <div className="space-y-5">
            <div className="rounded-2xl border border-slate-200/90 bg-white p-6 shadow-sm space-y-2">
              <span className="text-[10px] font-bold uppercase tracking-wider text-teal-700">
                Scientific Protocol &amp; Validation Boundaries
              </span>
              <h2 className="text-lg font-bold text-slate-900">
                LeadSight Bangladesh — Cohort Design, Confounding Control &amp; Scope Limits
              </h2>
              <p className="text-xs text-slate-600 leading-relaxed max-w-3xl">
                LeadSight is a non-diagnostic population risk-triage instrument trained on Bangladesh MICS 2025 (MICS7) survey microdata. It estimates the probability of elevated childhood blood lead (≥ 5 µg/dL) solely from 15 parent-accessible geographic, housing, and behavioral indicators.
              </p>
            </div>

            <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
              <div className="rounded-2xl border border-slate-200/90 border-t-[3px] border-t-teal-700 bg-white p-5 shadow-sm space-y-2.5">
                <div className="flex items-center gap-2 text-teal-800 font-bold text-sm">
                  <Database className="w-4 h-4" /> Cohort &amp; Linkage
                </div>
                <ul className="text-xs text-slate-600 space-y-2 leading-relaxed list-disc pl-4">
                  <li><strong>n = 10,622</strong> children aged 12–59 months linked 100% from MICS7 <code className="text-slate-800">CH.sav</code> + <code className="text-slate-800">HH.sav</code> on <code className="text-slate-800">HH1/HH2</code>.</li>
                  <li><strong>67 geographic units</strong> preserved (64 districts + Dhaka North, Dhaka South, and Chattogram City Corporations).</li>
                  <li><strong>38.51%</strong> survey-weighted national prevalence above 5 µg/dL using <code className="text-slate-800">chblweight</code>.</li>
                </ul>
              </div>

              <div className="rounded-2xl border border-slate-200/90 border-t-[3px] border-t-amber-700 bg-white p-5 shadow-sm space-y-2.5">
                <div className="flex items-center gap-2 text-amber-800 font-bold text-sm">
                  <Activity className="w-4 h-4" /> Leakage &amp; Confounding Guards
                </div>
                <ul className="text-xs text-slate-600 space-y-2 leading-relaxed list-disc pl-4">
                  <li><strong>5-Fold PSU-Grouped CV:</strong> Primary Sampling Units are strictly isolated across folds to prevent cluster leakage.</li>
                  <li><strong>Proxy Exclusion:</strong> Piped natural gas, water filters, and PCA wealth index were removed because they act as urban industrial-corridor confounders.</li>
                  <li><strong>Parsimony:</strong> L2 Logistic Regression selected over tree/neural families for superior calibration (ECE 0.0181) and exact log-odds attribution.</li>
                </ul>
              </div>

              <div className="rounded-2xl border border-slate-200/90 border-t-[3px] border-t-rose-700 bg-white p-5 shadow-sm space-y-2.5">
                <div className="flex items-center gap-2 text-rose-800 font-bold text-sm">
                  <CheckCircle2 className="w-4 h-4" /> Scope &amp; Clinical Boundaries
                </div>
                <ul className="text-xs text-slate-600 space-y-2 leading-relaxed list-disc pl-4">
                  <li><strong>Geographic Disparity:</strong> Captures an 18.7-fold national cliff (93.7% Narayanganj vs. 5.0% Natore; Weighted ROC-AUC 0.7579).</li>
                  <li><strong>Within-District Ceiling:</strong> Limited within-district discrimination (0.5475) due to unmeasured micro-pathways (adulterated spices, cookware, dust).</li>
                  <li><strong>Non-Diagnostic:</strong> Cannot replace a clinical venous blood lead level (BLL) laboratory assay.</li>
                </ul>
              </div>
            </div>
          </div>
        )}
      </main>

      <footer
        className={`border-t mt-8 ${
          isDark
            ? "border-[#D5A629] bg-[#080807] text-[#DFC275]"
            : "border-slate-200/90 bg-white/80 text-slate-500"
        }`}
      >
        <div className="max-w-7xl mx-auto px-4 sm:px-6 py-3 flex flex-wrap items-center justify-between gap-2 text-[11px]">
          <span>
            <strong className={isDark ? "text-[#FFE184]" : "text-slate-700"}>LeadSight Bangladesh</strong> · Statistical Risk Triage (MICS 2025, n = 10,622 · 15 Parent-Accessible Features)
          </span>
          <span className="font-mono">
            Non-Diagnostic · Confirm elevated risk with clinical venous BLL testing
          </span>
        </div>
      </footer>
    </div>
  );
}
