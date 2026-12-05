import { useEffect, useState } from "react";
import {
  ShieldCheck,
  CheckCircle2,
  XCircle,
  BarChart3,
  ClipboardList,
  BookOpen,
  Map,
} from "lucide-react";
import ParentScreener from "./components/ParentScreener";
import BenchmarkDashboard from "./components/BenchmarkDashboard";
import EpidemiologyInsights from "./components/EpidemiologyInsights";

export default function App() {
  const [health, setHealth] = useState(null);
  const [error, setError] = useState(null);
  const [activeTab, setActiveTab] = useState("screener");

  useEffect(() => {
    fetch("/health")
      .then((r) => {
        if (!r.ok) throw new Error(`HTTP ${r.status}`);
        return r.json();
      })
      .then(setHealth)
      .catch((err) => setError(err.message));
  }, []);

  return (
    <div className="min-h-screen bg-[#F4F7F9] text-slate-900">
      {/* Top Institutional Header */}
      <header className="bg-white border-b border-slate-200/90 sticky top-0 z-20">
        <div className="max-w-7xl mx-auto px-4 sm:px-6 h-16 flex items-center justify-between gap-4">
          <div className="flex items-center gap-3">
            <div className="w-9 h-9 rounded-xl bg-teal-700 text-white flex items-center justify-center shadow-xs">
              <ShieldCheck className="w-5 h-5" />
            </div>
            <div>
              <h1 className="text-base sm:text-lg font-bold tracking-tight text-slate-900 leading-tight">
                LeadSight Bangladesh
              </h1>
              <p className="text-[11px] sm:text-xs text-slate-500">
                Childhood Lead Exposure Risk Intelligence · MICS 2025
              </p>
            </div>
          </div>

          <div className="flex items-center gap-2 text-xs px-3 py-1.5 rounded-full bg-slate-50 border border-slate-200 tabular-nums">
            {health ? (
              <>
                <CheckCircle2 className="w-3.5 h-3.5 text-teal-600" />
                <span className="font-medium text-slate-700">
                  API Online · n={health.n_children.toLocaleString()} · AUC {health.roc_auc_weighted}
                </span>
              </>
            ) : error ? (
              <>
                <XCircle className="w-3.5 h-3.5 text-rose-600" />
                <span className="font-medium text-rose-700">API Offline (port 8000)</span>
              </>
            ) : (
              <span className="text-slate-500">Connecting...</span>
            )}
          </div>
        </div>
      </header>

      <div className="max-w-7xl mx-auto px-4 sm:px-6 py-6 space-y-5">
        <div className="rounded-xl border border-amber-200/90 bg-amber-50/70 px-4 py-2.5 text-xs text-amber-950 flex items-center gap-2">
          <span className="font-bold uppercase tracking-wider text-[10px] px-2 py-0.5 rounded bg-amber-200/80 text-amber-900">
            Non-Diagnostic
          </span>
          <span>
            LeadSight estimates statistical risk from parent-reported MICS 2025 factors. It cannot
            replace a clinical venous blood lead test.
          </span>
        </div>

        {/* Clean Segmented Navigation */}
        <nav className="inline-flex p-1 rounded-xl bg-slate-200/70 border border-slate-200/80 overflow-x-auto max-w-full">
          {[
            { id: "screener", label: "1. Parent Risk Screener", icon: ClipboardList },
            { id: "benchmarks", label: "2. 4-Model Dashboard", icon: BarChart3 },
            { id: "insights", label: "3. Map & Feature Impact", icon: Map },
            { id: "methodology", label: "4. Methodology & Limits", icon: BookOpen },
          ].map(({ id, label, icon: Icon }) => (
            <button
              key={id}
              onClick={() => setActiveTab(id)}
              className={`flex items-center gap-2 px-4 py-2 rounded-lg text-sm font-medium transition cursor-pointer whitespace-nowrap ${
                activeTab === id
                  ? "bg-white text-teal-800 shadow-xs"
                  : "text-slate-600 hover:text-slate-900"
              }`}
            >
              <Icon className="w-4 h-4" />
              {label}
            </button>
          ))}
        </nav>

        <main>
          {activeTab === "screener" && <ParentScreener />}
          {activeTab === "benchmarks" && <BenchmarkDashboard />}
          {activeTab === "insights" && <EpidemiologyInsights />}
          {activeTab === "methodology" && (
            <div className="rounded-2xl border border-slate-200 bg-white p-6 space-y-4 text-sm text-slate-700 shadow-xs">
              <h2 className="text-lg font-semibold text-slate-900">Cohort, Confounding & Scope Limits</h2>
              <ul className="list-disc pl-5 space-y-2 text-slate-600">
                <li><strong>Cohort:</strong> 10,622 children aged 12–59 months linked 100% from MICS7 CH.sav + HH.sav.</li>
                <li><strong>Confounding Excluded:</strong> Piped natural gas, water filters, and PCA wealth index were removed because they act as urban industrial-corridor proxies.</li>
                <li><strong>Scope Limit:</strong> Strong national triaging (Weighted ROC-AUC 0.7579, ECE 0.0181) driven by an 18.7-fold geographic disparity (93.7% Narayanganj vs. 5.0% Natore), with limited within-district discrimination (0.5475) due to unmeasured micro-pathways (spices, cookware).</li>
              </ul>
            </div>
          )}
        </main>
      </div>
    </div>
  );
}
