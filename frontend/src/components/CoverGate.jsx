import { useEffect, useRef, useState } from "react";
import { ShieldCheck, AlertTriangle, Sparkles } from "lucide-react";

export default function CoverGate({ health, onEnter }) {
  const imgRef = useRef(null);
  const hintTimerRef = useRef(null);
  const [opening, setOpening] = useState(false);
  const [showHint, setShowHint] = useState(false);
  const [origin, setOrigin] = useState({ x: "50%", y: "46%" });

  const triggerReveal = () => {
    if (opening) return;
    if (imgRef.current) {
      const rect = imgRef.current.getBoundingClientRect();
      // Align portal origin to the anatomical brain center in leadsight-cover.jpeg
      const cx = Math.round(rect.left + rect.width * 0.5);
      const cy = Math.round(rect.top + rect.height * 0.48);
      setOrigin({ x: `${cx}px`, y: `${cy}px` });
    }
    setOpening(true);
    window.setTimeout(() => {
      onEnter();
    }, 1050);
  };

  const handleSingleClick = () => {
    if (opening) return;
    setShowHint(true);
    if (hintTimerRef.current) window.clearTimeout(hintTimerRef.current);
    hintTimerRef.current = window.setTimeout(() => setShowHint(false), 1800);
  };

  useEffect(() => {
    const onKeyDown = (e) => {
      if (e.key === "Enter" || e.key === " ") {
        e.preventDefault();
        triggerReveal();
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => {
      window.removeEventListener("keydown", onKeyDown);
      if (hintTimerRef.current) window.clearTimeout(hintTimerRef.current);
    };
  }, [opening]);

  return (
    <div
      onClick={handleSingleClick}
      onDoubleClick={triggerReveal}
      role="dialog"
      aria-modal="true"
      aria-label="LeadSight Bangladesh Cover Screen — Double-click to enter"
      style={{
        "--portal-x": origin.x,
        "--portal-y": origin.y,
      }}
      className={`fixed inset-0 z-50 bg-[#111A1E] text-white flex flex-col justify-between select-none overflow-hidden cursor-pointer ${
        opening ? "cover-portal-opening" : ""
      }`}
    >
      {/* Subtle Top Institutional Strip */}
      <div className="w-full px-5 sm:px-8 pt-3.5 pb-1 flex items-center justify-between gap-4 z-10">
        <div className="flex items-center gap-2.5">
          <div className="w-7 h-7 rounded-lg bg-gradient-to-br from-teal-500 to-teal-700 flex items-center justify-center ring-1 ring-white/15">
            <ShieldCheck className="w-4 h-4 text-white" />
          </div>
          <div className="flex items-center gap-2">
            <span className="text-sm font-bold tracking-tight text-white">
              LeadSight Bangladesh
            </span>
            <span className="hidden sm:inline-block text-[10px] font-mono font-semibold px-2 py-0.5 rounded-full bg-teal-500/15 text-teal-300 border border-teal-500/30">
              MICS 2025 · n={health ? health.n_children.toLocaleString() : "10,622"}
            </span>
          </div>
        </div>

        <div className="flex items-center gap-2 text-[11px] text-amber-200/90 bg-amber-500/10 border border-amber-400/25 px-2.5 py-1 rounded-full">
          <AlertTriangle className="w-3 h-3 shrink-0 text-amber-300" />
          <span className="hidden sm:inline">Non-Diagnostic Statistical Screening Tool</span>
          <span className="sm:hidden">Non-Diagnostic</span>
        </div>
      </div>

      {/* Main Uncropped Artwork Stage */}
      <div className="flex-1 relative flex items-center justify-center px-3 sm:px-6 py-2 min-h-0">
        <img
          ref={imgRef}
          src="/leadsight-cover.jpeg"
          alt="The Toxic Truth: UNICEF & Pure Earth (2020) editorial illustration of childhood lead neurotoxicity and Bangladesh exposure pathways"
          draggable={false}
          className={`max-h-full max-w-full w-auto h-auto object-contain rounded-xl shadow-[0_20px_60px_rgba(0,0,0,0.65)] ring-1 ring-white/10 ${
            opening ? "cover-art-zooming" : ""
          }`}
        />

        {/* Expanding luminous cortex halo synced to the radial portal */}
        {opening && (
          <div
            style={{ left: origin.x, top: origin.y }}
            className="fixed w-48 h-48 rounded-full border-2 border-teal-300/75 shadow-[0_0_60px_rgba(45,212,191,0.55)] pointer-events-none brain-ring-expanding"
          />
        )}

        {/* Single-click feedback pill so visitors immediately know to double-click */}
        {showHint && !opening && (
          <div className="absolute bottom-4 left-1/2 -translate-x-1/2 px-4 py-2 rounded-full bg-slate-950/90 border border-teal-400/50 text-teal-200 text-xs font-semibold shadow-lg backdrop-blur-md animate-bounce pointer-events-none">
            Double-click the brain to enter LeadSight
          </div>
        )}
      </div>

      {/* Sleek Bottom Executive Dock (Never Overlaps the Artwork) */}
      <div className="w-full border-t border-white/10 bg-[#0F181B]/95 backdrop-blur-md px-5 sm:px-8 py-3.5 z-10">
        <div className="max-w-7xl mx-auto flex flex-wrap items-center justify-between gap-3">
          <div className="flex flex-wrap items-center gap-x-5 gap-y-1 text-xs tabular-nums">
            <span className="text-slate-300">
              <strong className="text-rose-300 font-mono">38.5%</strong>{" "}
              <span className="text-slate-400">Weighted BLL ≥ 5 µg/dL</span>
            </span>
            <span className="hidden md:inline text-slate-600">|</span>
            <span className="text-slate-300">
              <strong className="text-teal-300 font-mono">18.7×</strong>{" "}
              <span className="text-slate-400">District Disparity (67 Units)</span>
            </span>
            <span className="hidden md:inline text-slate-600">|</span>
            <span className="text-slate-300">
              <strong className="text-white font-mono">
                AUC {health ? health.roc_auc_weighted : "0.7579"}
              </strong>{" "}
              <span className="text-slate-400">5-Fold PSU-Grouped CV</span>
            </span>
          </div>

          <div className="flex items-center gap-2.5">
            <div className="inline-flex items-center gap-2 px-4 py-2 rounded-xl bg-teal-500/15 border border-teal-400/40 text-teal-200 text-xs font-bold tracking-wide shadow-xs">
              <span className="w-2 h-2 rounded-full bg-teal-400 animate-ping" />
              <Sparkles className="w-3.5 h-3.5 text-teal-300" />
              <span>Double-Click Anywhere to Enter Dashboard</span>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
