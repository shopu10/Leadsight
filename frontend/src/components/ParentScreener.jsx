import { useEffect, useState } from "react";
import {
  AlertTriangle,
  CheckCircle2,
  Info,
  ShieldCheck,
  Loader2,
  ArrowRight,
  Cpu,
  Send,
  Sparkles,
  TrendingDown,
  MessageSquare,
  RotateCcw,
} from "lucide-react";

const EDU_OPTIONS = [
  { label: "No formal education / Pre-primary", value: 0 },
  { label: "Primary (Class 1–5)", value: 1 },
  { label: "Lower Secondary (Class 6–8)", value: 2 },
  { label: "Secondary / SSC (Class 9–10)", value: 3 },
  { label: "Higher Secondary / HSC (Class 11–12)", value: 4 },
  { label: "Higher (University / Degree)", value: 5 },
];

const FREQ_OPTIONS = [
  { label: "Not at all", value: 1 },
  { label: "Less than once a week", value: 2 },
  { label: "At least once a week", value: 3 },
  { label: "Almost every day", value: 4 },
];

const FLOOR_OPTIONS = [
  { label: "Earth / Sand / Mud", value: "Natural_Earth_Dung" },
  { label: "Cement", value: "Finished_Cement" },
  { label: "Ceramic Tiles / Finished Wood / Carpet", value: "Finished_Tiles_Other" },
  { label: "Wood Planks / Other Rudimentary", value: "Rudimentary_Other" },
];

const WALL_OPTIONS = [
  { label: "Tin / Corrugated Sheet", value: "Tin" },
  { label: "Cement / Concrete / Stone", value: "Cement_Concrete" },
  { label: "Bricks", value: "Bricks" },
  { label: "Mud / Bamboo / Palm / Natural", value: "Natural_Mud_Bamboo" },
  { label: "Wood Planks / Other", value: "Other_Wood" },
];

const PAINT_OPTIONS = [
  { label: "No paint on inside walls/doors/windows", value: "No_Paint" },
  { label: "Painted — good condition (not peeling)", value: "Good_Paint" },
  { label: "Painted — peeling, chipping, or cracking", value: "Peeling_Paint" },
];

const WATER_OPTIONS = [
  { label: "Shallow Tube Well / Borehole", value: "Tubewell_Shallow" },
  { label: "Deep Tube Well / Borehole", value: "Tubewell_Deep" },
  { label: "Piped Water into Home or Yard", value: "Piped_Dwelling_Yard" },
  { label: "Shared / Public Piped Tap", value: "Piped_Shared_Public" },
  { label: "Dug Well / Rainwater / Surface / Other", value: "Other_Water_Source" },
];

const QUICK_PROMPTS = [
  "Changing which thing lowers this child's risk the most?",
  "Does this child need a doctor checkup or blood test?",
  "Why was this risk tier predicted?",
];

const TIER_STYLES = {
  "Very High": {
    card: "border-rose-200 bg-rose-50/80",
    badge: "bg-rose-700 text-white",
    number: "text-rose-800",
    sub: "text-rose-900/80",
  },
  High: {
    card: "border-amber-200 bg-amber-50/80",
    badge: "bg-amber-600 text-white",
    number: "text-amber-800",
    sub: "text-amber-900/80",
  },
  Moderate: {
    card: "border-sky-200 bg-sky-50/80",
    badge: "bg-sky-700 text-white",
    number: "text-sky-900",
    sub: "text-sky-900/80",
  },
  Low: {
    card: "border-emerald-200 bg-emerald-50/80",
    badge: "bg-emerald-700 text-white",
    number: "text-emerald-900",
    sub: "text-emerald-900/80",
  },
};

const SELECT_CLS =
  "w-full rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm text-slate-900 shadow-xs focus:border-teal-600 focus:outline-none focus:ring-2 focus:ring-teal-600/15 transition";

export default function ParentScreener() {
  const [geo, setGeo] = useState(null);
  const [models, setModels] = useState([]);
  const [loadingInit, setLoadingInit] = useState(true);
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState(null);
  const [result, setResult] = useState(null);

  // Chatbot state
  const [chatMessages, setChatMessages] = useState([]);
  const [chatInput, setChatInput] = useState("");
  const [chatLoading, setChatLoading] = useState(false);
  const [chatMeta, setChatMeta] = useState(null);

  const [form, setForm] = useState({
    model_id: "logistic_regression",
    child_age_months: 30,
    child_sex: "Male",
    mother_education_ord: 3,
    division_code: "",
    district_code: "",
    area_type: "Urban",
    sleeping_rooms_capped: 2,
    floor_group: "Finished_Cement",
    wall_group: "Cement_Concrete",
    interior_paint: "No_Paint",
    water_source_group: "Tubewell_Shallow",
    pica_freq_ord: 1,
    contact_surma_ord: 1,
    nearby_battery_yes: 0,
    nearby_ewaste_yes: 0,
    nearby_auto_jewelry_yes: 0,
    nearby_unsure_any: 0,
    contact_high_risk_job: 0,
    contact_unsure_any: 0,
  });

  useEffect(() => {
    Promise.all([
      fetch("/api/v1/geo").then((r) => {
        if (!r.ok) throw new Error(`Geo API HTTP ${r.status}`);
        return r.json();
      }),
      fetch("/api/v1/models").then((r) => {
        if (!r.ok) throw new Error(`Models API HTTP ${r.status}`);
        return r.json();
      }),
    ])
      .then(([geoData, modelsData]) => {
        setGeo(geoData);
        setModels(modelsData.models || []);
        const defaultDiv = geoData.division_to_districts["30"]
          ? "30"
          : Object.keys(geoData.division_to_districts)[0];
        const defaultDist = geoData.division_to_districts[defaultDiv][0].code;
        setForm((prev) => ({
          ...prev,
          model_id: modelsData.default_model_id || "logistic_regression",
          division_code: defaultDiv,
          district_code: defaultDist,
        }));
      })
      .catch((err) => setError(err.message))
      .finally(() => setLoadingInit(false));
  }, []);

  const runPrediction = async (payload) => {
    setSubmitting(true);
    setError(null);
    try {
      const res = await fetch("/api/v1/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      if (!res.ok) {
        const errBody = await res.json().catch(() => ({}));
        throw new Error(errBody.detail || `Prediction failed (HTTP ${res.status})`);
      }
      setResult(await res.json());
      setChatMessages([]);
      setChatMeta(null);
    } catch (err) {
      setError(err.message);
    } finally {
      setSubmitting(false);
    }
  };

  const handleDivisionChange = (divCode) => {
    const firstDist = geo.division_to_districts[divCode][0].code;
    setForm((prev) => ({ ...prev, division_code: divCode, district_code: firstDist }));
  };

  const handleModelChange = (modelId) => {
    const updated = { ...form, model_id: modelId };
    setForm(updated);
    if (result) {
      runPrediction(updated);
    }
  };

  const handleSubmit = async (e) => {
    e.preventDefault();
    await runPrediction(form);
  };

  const sendChatMessage = async (textToSend) => {
    const trimmed = textToSend.trim();
    if (!trimmed || chatLoading) return;

    const historyPayload = chatMessages
      .slice(-6)
      .map(({ role, content }) => ({ role, content }));

    setChatMessages((prev) => [...prev, { role: "user", content: trimmed }]);
    setChatInput("");
    setChatLoading(true);

    try {
      const res = await fetch("/api/v1/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          message: trimmed,
          assessment: result ? form : null,
          history: historyPayload,
        }),
      });
      if (!res.ok) {
        const errBody = await res.json().catch(() => ({}));
        throw new Error(errBody.detail || `Chat API HTTP ${res.status}`);
      }
      const data = await res.json();
      setChatMeta({
        source: data.source,
        model_used: data.model_used,
        requires_urgent_checkup: data.requires_urgent_checkup,
      });
      setChatMessages((prev) => [...prev, { role: "assistant", content: data.reply }]);
    } catch (err) {
      setChatMessages((prev) => [
        ...prev,
        { role: "assistant", content: `Unable to reach LeadSight Assistant: ${err.message}` },
      ]);
    } finally {
      setChatLoading(false);
    }
  };

  const handleChatSubmit = (e) => {
    e.preventDefault();
    sendChatMessage(chatInput);
  };

  if (loadingInit) {
    return (
      <div className="flex items-center gap-2 text-slate-500 py-16 justify-center">
        <Loader2 className="w-5 h-5 animate-spin text-teal-700" /> Loading Bangladesh registry & ML models...
      </div>
    );
  }

  const divCodes = geo
    ? Object.keys(geo.division_labels).sort((a, b) =>
        geo.division_labels[a].localeCompare(geo.division_labels[b])
      )
    : [];
  const distList = geo && form.division_code ? geo.division_to_districts[form.division_code] || [] : [];

  const visibleFactors = result ? result.contributions : [];
  const maxAbsShift = Math.max(0.25, ...visibleFactors.map((f) => Math.abs(f.LogOdds_Shift)));
  const tierStyle = result ? TIER_STYLES[result.tier] : null;
  const activeModelMeta = models.find((m) => m.id === form.model_id);
  const isUrgentTier = result && (result.tier === "Very High" || result.tier === "High");
  const helpfulScenarios = result
    ? (result.modifiable_scenarios || []).filter((s) => s.delta_pp < 0)
    : [];

  return (
    <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
      {/* LEFT: MODEL SELECTOR + 15-QUESTION FORM */}
      <form
        onSubmit={handleSubmit}
        className="lg:col-span-7 space-y-6 rounded-2xl border border-slate-200/90 bg-white p-6 shadow-xs"
      >
        <div className="border-b border-slate-100 pb-4">
          <h2 className="text-lg font-semibold text-slate-900">15-Question Parent Risk Screener</h2>
          <p className="text-xs text-slate-500 mt-1">
            Validated strictly for children aged 12–59 months in Bangladesh. No blood test or lab report required.
          </p>
        </div>

        {/* Model Selector Section */}
        <div className="space-y-3">
          <div className="flex items-center justify-between">
            <h3 className="text-[11px] font-bold uppercase tracking-widest text-teal-700 flex items-center gap-1.5">
              <Cpu className="w-3.5 h-3.5" /> Prediction Model
            </h3>
            <span className="text-[11px] text-slate-500">5-Fold PSU-Grouped CV (MICS 2025)</span>
          </div>

          <div className="grid grid-cols-1 sm:grid-cols-2 gap-2.5">
            {models.map((m) => {
              const selected = form.model_id === m.id;
              return (
                <button
                  key={m.id}
                  type="button"
                  onClick={() => handleModelChange(m.id)}
                  className={`text-left rounded-xl border p-3 transition cursor-pointer ${
                    selected
                      ? "border-teal-700 bg-teal-50/70 ring-2 ring-teal-700/15"
                      : "border-slate-200 bg-slate-50/50 hover:border-slate-300"
                  }`}
                >
                  <div className="flex items-center justify-between gap-2">
                    <span className="text-xs font-semibold text-slate-900">{m.name}</span>
                    {m.recommended ? (
                      <span className="px-2 py-0.5 rounded-full text-[10px] font-bold bg-teal-700 text-white">
                        Recommended
                      </span>
                    ) : (
                      <span className="px-2 py-0.5 rounded-full text-[10px] font-medium bg-slate-200/80 text-slate-600">
                        Non-Linear
                      </span>
                    )}
                  </div>
                  <div className="flex items-center gap-3 mt-1.5 text-[11px] font-mono text-slate-600 tabular-nums">
                    <span>AUC {m.roc_auc_weighted.toFixed(4)}</span>
                    <span>ECE {m.ece_weighted.toFixed(4)}</span>
                  </div>
                  <p className="text-[11px] text-slate-500 mt-1 leading-snug">{m.description}</p>
                </button>
              );
            })}
          </div>
        </div>

        {/* Section A */}
        <div className="space-y-4 pt-4 border-t border-slate-100">
          <h3 className="text-[11px] font-bold uppercase tracking-widest text-teal-700">
            A. Child & Caregiver
          </h3>
          <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
            <label className="block text-sm">
              <div className="flex justify-between text-slate-700 mb-1.5">
                <span>1. Child&apos;s Age</span>
                <span className="font-semibold text-teal-800 tabular-nums">{form.child_age_months} months</span>
              </div>
              <input
                type="range"
                min={12}
                max={59}
                value={form.child_age_months}
                onChange={(e) => setForm({ ...form, child_age_months: Number(e.target.value) })}
                className="w-full accent-teal-700 cursor-pointer"
              />
              <div className="flex justify-between text-[11px] text-slate-400 mt-0.5 tabular-nums">
                <span>12 mo</span>
                <span>59 mo</span>
              </div>
            </label>

            <div className="text-sm">
              <span className="text-slate-700 block mb-1.5">2. Child&apos;s Sex</span>
              <div className="grid grid-cols-2 gap-2">
                {["Male", "Female"].map((sex) => (
                  <button
                    key={sex}
                    type="button"
                    onClick={() => setForm({ ...form, child_sex: sex })}
                    className={`py-2 rounded-lg border text-sm font-medium transition cursor-pointer ${
                      form.child_sex === sex
                        ? "border-teal-700 bg-teal-50 text-teal-900 shadow-2xs"
                        : "border-slate-200 bg-slate-50/70 text-slate-600 hover:border-slate-300"
                    }`}
                  >
                    {sex}
                  </button>
                ))}
              </div>
            </div>
          </div>

          <label className="block text-sm">
            <span className="text-slate-700 block mb-1.5">3. Mother&apos;s Highest Education</span>
            <select
              value={form.mother_education_ord}
              onChange={(e) => setForm({ ...form, mother_education_ord: Number(e.target.value) })}
              className={SELECT_CLS}
            >
              {EDU_OPTIONS.map((o) => (
                <option key={o.value} value={o.value}>{o.label}</option>
              ))}
            </select>
          </label>
        </div>

        {/* Section B */}
        <div className="space-y-4 pt-4 border-t border-slate-100">
          <h3 className="text-[11px] font-bold uppercase tracking-widest text-teal-700">
            B. Location & Home Conditions
          </h3>
          <div className="grid grid-cols-1 sm:grid-cols-3 gap-4">
            <label className="block text-sm">
              <span className="text-slate-700 block mb-1.5">4. Division</span>
              <select
                value={form.division_code}
                onChange={(e) => handleDivisionChange(e.target.value)}
                className={SELECT_CLS}
              >
                {divCodes.map((c) => (
                  <option key={c} value={c}>{geo.division_labels[c]}</option>
                ))}
              </select>
            </label>

            <label className="block text-sm">
              <span className="text-slate-700 block mb-1.5">5. District / City Corp</span>
              <select
                value={form.district_code}
                onChange={(e) => setForm({ ...form, district_code: e.target.value })}
                className={SELECT_CLS}
              >
                {distList.map((d) => (
                  <option key={d.code} value={d.code}>{d.name}</option>
                ))}
              </select>
            </label>

            <div className="text-sm">
              <span className="text-slate-700 block mb-1.5">6. Area Type</span>
              <div className="grid grid-cols-2 gap-2">
                {["Urban", "Rural"].map((a) => (
                  <button
                    key={a}
                    type="button"
                    onClick={() => setForm({ ...form, area_type: a })}
                    className={`py-2 rounded-lg border text-sm font-medium transition cursor-pointer ${
                      form.area_type === a
                        ? "border-teal-700 bg-teal-50 text-teal-900 shadow-2xs"
                        : "border-slate-200 bg-slate-50/70 text-slate-600 hover:border-slate-300"
                    }`}
                  >
                    {a}
                  </button>
                ))}
              </div>
            </div>
          </div>

          <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
            <label className="block text-sm">
              <span className="text-slate-700 block mb-1.5">7. Rooms Used for Sleeping</span>
              <select
                value={form.sleeping_rooms_capped}
                onChange={(e) => setForm({ ...form, sleeping_rooms_capped: Number(e.target.value) })}
                className={SELECT_CLS}
              >
                <option value={1}>1 room</option>
                <option value={2}>2 rooms</option>
                <option value={3}>3 rooms</option>
                <option value={4}>4 or more rooms</option>
              </select>
            </label>

            <label className="block text-sm">
              <span className="text-slate-700 block mb-1.5">8. Main Floor Material</span>
              <select
                value={form.floor_group}
                onChange={(e) => setForm({ ...form, floor_group: e.target.value })}
                className={SELECT_CLS}
              >
                {FLOOR_OPTIONS.map((o) => <option key={o.value} value={o.value}>{o.label}</option>)}
              </select>
            </label>

            <label className="block text-sm">
              <span className="text-slate-700 block mb-1.5">9. Inside Wall / Door Paint</span>
              <select
                value={form.interior_paint}
                onChange={(e) => setForm({ ...form, interior_paint: e.target.value })}
                className={SELECT_CLS}
              >
                {PAINT_OPTIONS.map((o) => <option key={o.value} value={o.value}>{o.label}</option>)}
              </select>
            </label>

            <label className="block text-sm">
              <span className="text-slate-700 block mb-1.5">10. Main Exterior Wall</span>
              <select
                value={form.wall_group}
                onChange={(e) => setForm({ ...form, wall_group: e.target.value })}
                className={SELECT_CLS}
              >
                {WALL_OPTIONS.map((o) => <option key={o.value} value={o.value}>{o.label}</option>)}
              </select>
            </label>
          </div>

          <label className="block text-sm">
            <span className="text-slate-700 block mb-1.5">11. Main Drinking Water Source</span>
            <select
              value={form.water_source_group}
              onChange={(e) => setForm({ ...form, water_source_group: e.target.value })}
              className={SELECT_CLS}
            >
              {WATER_OPTIONS.map((o) => <option key={o.value} value={o.value}>{o.label}</option>)}
            </select>
          </label>
        </div>

        {/* Section C */}
        <div className="space-y-4 pt-4 border-t border-slate-100">
          <h3 className="text-[11px] font-bold uppercase tracking-widest text-teal-700">
            C. Daily Habits & Nearby Lead Sources (Last 3 Months)
          </h3>
          <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
            <label className="block text-sm">
              <span className="text-slate-700 block mb-1.5">12. Child eats soil / dirt / paint chips</span>
              <select
                value={form.pica_freq_ord}
                onChange={(e) => setForm({ ...form, pica_freq_ord: Number(e.target.value) })}
                className={SELECT_CLS}
              >
                {FREQ_OPTIONS.map((o) => <option key={o.value} value={o.value}>{o.label}</option>)}
              </select>
            </label>

            <label className="block text-sm">
              <span className="text-slate-700 block mb-1.5">13. Household contact uses surma (kohl)</span>
              <select
                value={form.contact_surma_ord}
                onChange={(e) => setForm({ ...form, contact_surma_ord: Number(e.target.value) })}
                className={SELECT_CLS}
              >
                {FREQ_OPTIONS.map((o) => <option key={o.value} value={o.value}>{o.label}</option>)}
              </select>
            </label>
          </div>

          <div className="text-sm space-y-2">
            <span className="text-slate-700 block">14. Workshops located near your home (check all that apply):</span>
            <div className="grid grid-cols-1 sm:grid-cols-2 gap-2">
              {[
                ["nearby_battery_yes", "Battery making / melting / breaking"],
                ["nearby_ewaste_yes", "E-waste recycling (phones/scrap)"],
                ["nearby_auto_jewelry_yes", "Auto repair garage or jewelry shop"],
                ["nearby_unsure_any", "Not sure about nearby workshops"],
              ].map(([key, label]) => (
                <label
                  key={key}
                  className={`flex items-center gap-2.5 rounded-lg border px-3 py-2.5 cursor-pointer transition ${
                    form[key] === 1
                      ? "border-teal-600 bg-teal-50/70 text-teal-950"
                      : "border-slate-200 bg-slate-50/50 text-slate-700 hover:border-slate-300"
                  }`}
                >
                  <input
                    type="checkbox"
                    checked={form[key] === 1}
                    onChange={(e) => setForm({ ...form, [key]: e.target.checked ? 1 : 0 })}
                    className="accent-teal-700 w-4 h-4 rounded"
                  />
                  <span className="text-xs font-medium">{label}</span>
                </label>
              ))}
            </div>
          </div>

          <div className="text-sm">
            <span className="text-slate-700 block mb-1.5">
              15. Does any regular contact work in battery, e-waste, auto repair, or jewelry?
            </span>
            <div className="grid grid-cols-3 gap-2">
              {[
                { label: "No", job: 0, unsure: 0 },
                { label: "Yes", job: 1, unsure: 0 },
                { label: "Not sure", job: 0, unsure: 1 },
              ].map((opt) => {
                const active =
                  form.contact_high_risk_job === opt.job && form.contact_unsure_any === opt.unsure;
                return (
                  <button
                    key={opt.label}
                    type="button"
                    onClick={() =>
                      setForm({ ...form, contact_high_risk_job: opt.job, contact_unsure_any: opt.unsure })
                    }
                    className={`py-2 rounded-lg border text-sm font-medium transition cursor-pointer ${
                      active
                        ? "border-teal-700 bg-teal-50 text-teal-900 shadow-2xs"
                        : "border-slate-200 bg-slate-50/70 text-slate-600 hover:border-slate-300"
                    }`}
                  >
                    {opt.label}
                  </button>
                );
              })}
            </div>
          </div>
        </div>

        <button
          type="submit"
          disabled={submitting}
          className="w-full py-3 rounded-xl bg-teal-700 hover:bg-teal-800 text-white font-semibold shadow-sm transition flex items-center justify-center gap-2 cursor-pointer disabled:opacity-60"
        >
          {submitting ? <Loader2 className="w-4 h-4 animate-spin" /> : <ArrowRight className="w-4 h-4" />}
          {submitting
            ? "Evaluating Risk Profile..."
            : `Estimate Lead Risk (${activeModelMeta ? activeModelMeta.name : "Logistic Regression"})`}
        </button>

        {error && (
          <div className="rounded-lg border border-rose-200 bg-rose-50 p-3 text-sm text-rose-800">
            {error}
          </div>
        )}
      </form>

      {/* RIGHT: LIVE PREDICTION, DIVERGING TORNADO CHART, WHAT-IF SIMULATOR & GEMINI ADVISOR */}
      <div className="lg:col-span-5 space-y-5">
        {!result ? (
          <div className="rounded-2xl border border-dashed border-slate-300 bg-white/70 p-10 text-center">
            <div className="w-12 h-12 rounded-full bg-teal-50 text-teal-700 flex items-center justify-center mx-auto mb-3">
              <ShieldCheck className="w-6 h-6" />
            </div>
            <p className="font-semibold text-slate-800">Awaiting Assessment Input</p>
            <p className="text-xs text-slate-500 mt-1.5 leading-relaxed max-w-xs mx-auto">
              Select a model, complete the 15 household questions, and click{" "}
              <strong>Estimate Lead Risk</strong> to generate factor attribution, what-if reductions,
              and AI guidance.
            </p>
          </div>
        ) : (
          <>
            {/* 1. Primary Risk Summary Card */}
            <div className={`rounded-2xl border p-6 shadow-xs ${tierStyle.card}`}>
              <div className="flex items-center justify-between gap-2 pb-3 mb-3 border-b border-black/5 text-[11px]">
                <span className="font-semibold text-slate-700 flex items-center gap-1.5">
                  <Cpu className="w-3.5 h-3.5 text-teal-700" />
                  {result.model_name}
                </span>
                <span className="font-mono text-slate-600 tabular-nums">
                  AUC {result.model_roc_auc_weighted.toFixed(4)} • ECE {result.model_ece_weighted.toFixed(4)}
                </span>
              </div>

              <div className="flex items-start justify-between gap-3">
                <div>
                  <p className="text-[11px] font-bold uppercase tracking-wider text-slate-600">
                    Estimated Risk (≥ 5 <span className="normal-case">µg/dL</span>)
                  </p>
                  <p className={`text-5xl font-bold tracking-tight mt-1 tabular-nums ${tierStyle.number}`}>
                    {result.probability_pct.toFixed(1)}%
                  </p>
                </div>
                <span className={`px-3 py-1 rounded-full text-xs font-bold shadow-2xs ${tierStyle.badge}`}>
                  {result.tier} Risk
                </span>
              </div>

              <div className={`mt-4 pt-3 border-t border-black/5 text-xs space-y-1 ${tierStyle.sub}`}>
                <p>
                  National weighted average:{" "}
                  <strong className="tabular-nums">{result.national_weighted_avg_pct.toFixed(1)}%</strong>{" "}
                  ({result.probability_pct >= result.national_weighted_avg_pct ? "+" : ""}
                  {(result.probability_pct - result.national_weighted_avg_pct).toFixed(1)} pp)
                </p>
                <p>
                  MICS 2025 observed rate in this tier:{" "}
                  <strong className="tabular-nums">{result.oof_observed_weighted_pct?.toFixed(1)}%</strong>{" "}
                  (n = {result.oof_n_children?.toLocaleString()} children)
                </p>
              </div>

              {isUrgentTier && (
                <div className="mt-4 rounded-xl border border-rose-300/80 bg-white/90 p-3 flex items-start gap-2.5 text-xs text-rose-900">
                  <AlertTriangle className="w-4 h-4 text-rose-600 shrink-0 mt-0.5" />
                  <div>
                    <p className="font-semibold">Clinical Checkup Recommended</p>
                    <p className="text-rose-800/90 mt-0.5 leading-snug">
                      This child falls in the <strong>{result.tier} Risk</strong> tier. Schedule a pediatrician
                      visit and ask about a laboratory venous blood lead level (BLL) test.
                    </p>
                  </div>
                </div>
              )}
            </div>

            {/* 2. Professional Centered Diverging Tornado Chart (All 4 Models) */}
            <div className="rounded-2xl border border-slate-200/90 bg-white p-5 shadow-xs space-y-4">
              <div className="flex items-start justify-between gap-2 border-b border-slate-100 pb-3">
                <div>
                  <h3 className="text-sm font-semibold text-slate-900">Risk Factor Attribution</h3>
                  <p className="text-[11px] text-slate-500 mt-0.5">
                    All 15 parent features vs. MICS 2025 national average (0.00 baseline)
                  </p>
                </div>
                <span
                  className={`px-2.5 py-1 rounded-full text-[10px] font-semibold shrink-0 ${
                    result.explanation_type === "exact_log_odds"
                      ? "bg-teal-50 text-teal-800 border border-teal-200"
                      : "bg-slate-100 text-slate-700 border border-slate-200"
                  }`}
                >
                  {result.explanation_type === "exact_log_odds"
                    ? "Exact Log-Odds"
                    : "Marginal Log-Odds"}
                </span>
              </div>

              {/* Diverging Axis Legend */}
              <div className="grid grid-cols-2 text-[10px] font-semibold uppercase tracking-wider px-1">
                <span className="text-teal-700 text-left">← Protective (Lowers Risk)</span>
                <span className="text-rose-700 text-right">Increases Risk →</span>
              </div>

              <div className="space-y-3">
                {visibleFactors.map((f) => {
                  const isNeutral = Math.abs(f.LogOdds_Shift) < 0.0005;
                  const pct = isNeutral ? 0 : Math.min(100, (Math.abs(f.LogOdds_Shift) / maxAbsShift) * 100);
                  const isRisk = f.LogOdds_Shift > 0;
                  return (
                    <div key={f.Factor} className="space-y-1">
                      <div className="flex items-center justify-between gap-2 text-xs">
                        <span className="text-slate-800 font-medium truncate">{f.Factor}</span>
                        <div className="flex items-center gap-1.5 shrink-0 font-mono tabular-nums">
                          <span
                            className={`text-[11px] font-semibold ${
                              isNeutral ? "text-slate-400" : isRisk ? "text-rose-700" : "text-teal-700"
                            }`}
                          >
                            {!isNeutral && isRisk ? "+" : ""}
                            {f.LogOdds_Shift.toFixed(3)}
                          </span>
                          <span
                            className={`px-1.5 py-0.5 rounded text-[10px] font-semibold ${
                              isNeutral
                                ? "bg-slate-100 text-slate-500 border border-slate-200/80"
                                : isRisk
                                  ? "bg-rose-50 text-rose-700 border border-rose-200/80"
                                  : "bg-teal-50 text-teal-700 border border-teal-200/80"
                            }`}
                          >
                            {f.Odds_Multiplier.toFixed(2)}×
                          </span>
                        </div>
                      </div>

                      {/* Centered Diverging Bar Track */}
                      <div className="relative grid grid-cols-2 h-2 rounded-full bg-slate-100 overflow-hidden">
                        {/* Left (Protective) Half */}
                        <div className="flex justify-end border-r border-slate-400/70 pr-px">
                          {!isNeutral && !isRisk && (
                            <div
                              className="h-full rounded-l-full bg-gradient-to-l from-teal-600 to-teal-500 transition-all duration-300"
                              style={{ width: `${pct}%` }}
                            />
                          )}
                        </div>
                        {/* Right (Risk-Increasing) Half */}
                        <div className="flex justify-start pl-px">
                          {!isNeutral && isRisk && (
                            <div
                              className="h-full rounded-r-full bg-gradient-to-r from-rose-600 to-rose-500 transition-all duration-300"
                              style={{ width: `${pct}%` }}
                            />
                          )}
                        </div>
                      </div>
                    </div>
                  );
                })}
              </div>

              <div className="pt-2.5 border-t border-slate-100 flex items-center justify-between text-[10px] text-slate-500">
                <span>
                  {result.explanation_type === "exact_log_odds"
                    ? "Exact additive linear log-odds decomposition (error < 1e-12)."
                    : `Computed by resetting each factor group to the MICS7 mean in ${result.model_name}.`}
                </span>
              </div>
            </div>

            {/* 3. Real Model What-If Risk Reduction Simulator */}
            {helpfulScenarios.length > 0 && (
              <div className="rounded-2xl border border-slate-200/90 bg-white p-5 shadow-xs space-y-3">
                <div className="flex items-center justify-between border-b border-slate-100 pb-2.5">
                  <h3 className="text-sm font-semibold text-slate-900 flex items-center gap-1.5">
                    <TrendingDown className="w-4 h-4 text-teal-700" />
                    Simulated Risk Reductions
                  </h3>
                  <span className="text-[11px] text-slate-500">Live Counterfactuals</span>
                </div>
                <div className="space-y-2">
                  {helpfulScenarios.map((sc, idx) => (
                    <div
                      key={idx}
                      className={`rounded-xl border px-3.5 py-2.5 flex items-center justify-between gap-3 ${
                        sc.is_combined
                          ? "border-teal-300 bg-teal-50/70"
                          : "border-slate-100 bg-slate-50/70"
                      }`}
                    >
                      <div className="min-w-0">
                        <p className="text-xs font-semibold text-slate-800 leading-snug">
                          {sc.action}
                        </p>
                        <p className="text-[11px] text-slate-500 mt-0.5 tabular-nums">
                          New estimate: <strong>{sc.new_probability_pct.toFixed(1)}%</strong> ({sc.new_tier} Risk)
                        </p>
                      </div>
                      <span className="px-2 py-1 rounded-lg bg-emerald-100 text-emerald-800 font-mono text-xs font-bold tabular-nums shrink-0">
                        {sc.delta_pp.toFixed(1)} pp
                      </span>
                    </div>
                  ))}
                </div>
              </div>
            )}

            {/* 4. LeadSight AI Risk Advisor (Gemini API Grounded Chatbot) */}
            <div className="rounded-2xl border border-teal-200/80 bg-white p-5 shadow-xs space-y-3.5">
              <div className="flex items-center justify-between gap-2 border-b border-slate-100 pb-2.5">
                <div className="flex items-center gap-2">
                  <div className="w-7 h-7 rounded-lg bg-teal-700 text-white flex items-center justify-center">
                    <Sparkles className="w-4 h-4" />
                  </div>
                  <div>
                    <h3 className="text-sm font-semibold text-slate-900">LeadSight AI Advisor</h3>
                    <p className="text-[11px] text-slate-500">
                      Grounded in your {result.model_name} results & MICS 2025 data
                    </p>
                  </div>
                </div>
                <div className="flex items-center gap-1.5">
                  {chatMeta && (
                    <span
                      className={`px-2 py-0.5 rounded-full text-[10px] font-semibold ${
                        chatMeta.source === "gemini_api"
                          ? "bg-teal-50 text-teal-800 border border-teal-200"
                          : "bg-slate-100 text-slate-600 border border-slate-200"
                      }`}
                    >
                      {chatMeta.source === "gemini_api" ? "Gemini Live" : "Local Grounded"}
                    </span>
                  )}
                  {chatMessages.length > 0 && (
                    <button
                      type="button"
                      onClick={() => {
                        setChatMessages([]);
                        setChatMeta(null);
                      }}
                      title="Clear chat"
                      className="p-1 rounded-md text-slate-400 hover:text-slate-700 hover:bg-slate-100 transition cursor-pointer"
                    >
                      <RotateCcw className="w-3.5 h-3.5" />
                    </button>
                  )}
                </div>
              </div>

              {/* Quick Starter Prompts */}
              <div className="flex flex-wrap gap-1.5">
                {QUICK_PROMPTS.map((q) => (
                  <button
                    key={q}
                    type="button"
                    disabled={chatLoading}
                    onClick={() => sendChatMessage(q)}
                    className="text-[11px] text-left px-2.5 py-1.5 rounded-lg border border-slate-200 bg-slate-50 hover:border-teal-500 hover:bg-teal-50/60 text-slate-700 transition cursor-pointer disabled:opacity-50"
                  >
                    {q}
                  </button>
                ))}
              </div>

              {/* Conversation Thread */}
              <div className="space-y-2.5 max-h-72 overflow-y-auto pr-1">
                {chatMessages.length === 0 ? (
                  <div className="rounded-xl border border-dashed border-slate-200 bg-slate-50/50 p-3.5 text-xs text-slate-500 flex items-start gap-2">
                    <MessageSquare className="w-4 h-4 text-teal-700 shrink-0 mt-0.5" />
                    <span>
                      Ask which household change lowers this child&apos;s risk the most, whether a
                      blood lead checkup is needed, or how {result.model_name} scored this profile.
                    </span>
                  </div>
                ) : (
                  chatMessages.map((msg, idx) => (
                    <div
                      key={idx}
                      className={`rounded-xl px-3.5 py-2.5 text-xs leading-relaxed whitespace-pre-wrap ${
                        msg.role === "user"
                          ? "bg-teal-700 text-white ml-8"
                          : "bg-slate-100/90 text-slate-800 mr-4 border border-slate-200/70"
                      }`}
                    >
                      {msg.content}
                    </div>
                  ))
                )}
                {chatLoading && (
                  <div className="flex items-center gap-2 text-xs text-slate-500 px-2 py-1">
                    <Loader2 className="w-3.5 h-3.5 animate-spin text-teal-700" />
                    Analyzing child risk profile...
                  </div>
                )}
              </div>

              {/* Chat Input */}
              <form onSubmit={handleChatSubmit} className="flex items-center gap-2 pt-1">
                <input
                  type="text"
                  value={chatInput}
                  onChange={(e) => setChatInput(e.target.value)}
                  placeholder="Ask about risk reduction or checkups..."
                  className="flex-1 rounded-lg border border-slate-300 bg-white px-3 py-2 text-xs text-slate-900 focus:border-teal-600 focus:outline-none focus:ring-2 focus:ring-teal-600/15"
                />
                <button
                  type="submit"
                  disabled={chatLoading || !chatInput.trim()}
                  className="px-3.5 py-2 rounded-lg bg-teal-700 hover:bg-teal-800 text-white text-xs font-semibold flex items-center gap-1.5 transition cursor-pointer disabled:opacity-50"
                >
                  <Send className="w-3.5 h-3.5" />
                  Ask
                </button>
              </form>
            </div>

            {/* 5. Actionable Guidance */}
            <div className="rounded-2xl border border-slate-200/90 bg-white p-5 shadow-xs space-y-3">
              <h3 className="text-sm font-semibold text-slate-900 border-b border-slate-100 pb-2.5">
                Actionable Guidance
              </h3>
              <div className="space-y-2.5">
                {result.recommendations.map((rec, idx) => (
                  <div key={idx} className="rounded-xl border border-slate-100 bg-slate-50/80 p-3.5">
                    <div className="flex items-center gap-2 text-xs font-semibold text-slate-900">
                      {rec.priority.includes("High") ? (
                        <AlertTriangle className="w-4 h-4 text-rose-600 shrink-0" />
                      ) : rec.priority.includes("Actionable") || rec.priority.includes("Recommended") ? (
                        <Info className="w-4 h-4 text-amber-600 shrink-0" />
                      ) : (
                        <CheckCircle2 className="w-4 h-4 text-teal-700 shrink-0" />
                      )}
                      <span>
                        <span className="uppercase text-[10px] tracking-wider text-slate-500 mr-1.5">
                          [{rec.priority}]
                        </span>
                        {rec.title}
                      </span>
                    </div>
                    <p className="text-xs text-slate-600 mt-1.5 leading-relaxed">{rec.detail}</p>
                  </div>
                ))}
              </div>
            </div>
          </>
        )}
      </div>
    </div>
  );
}
