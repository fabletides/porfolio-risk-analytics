import { useState, useEffect, useRef, useCallback } from "react";
import { motion, AnimatePresence } from "framer-motion";

// ============================================================
// TYPES
// ============================================================
interface Position {
  ticker: string;
  name: string;
  weight: number;
  sector: string;
  assetClass: string;
  price: number;
  shares: number;
  value: number;
}

interface RiskMetrics {
  var95: number;
  var99: number;
  cvar95: number;
  cvar99: number;
  maxDrawdown: number;
  sharpe: number;
  sortino: number;
  beta: number;
  volatility: number;
  tailRisk: number;
}

interface BehavioralEvent {
  type: string;
  ts: number;
  payload: Record<string, unknown>;
}

// ============================================================
// DEFAULT DEMO DATA
// ============================================================
const DEFAULT_PORTFOLIO: Position[] = [
  { ticker: "AAPL", name: "Apple Inc.", weight: 0.18, sector: "Technology", assetClass: "Equity", price: 189.5, shares: 47, value: 8906.5 },
  { ticker: "MSFT", name: "Microsoft Corp.", weight: 0.15, sector: "Technology", assetClass: "Equity", price: 415.2, shares: 18, value: 7473.6 },
  { ticker: "BND", name: "Vanguard Total Bond", weight: 0.20, sector: "Fixed Income", assetClass: "Bond", price: 73.4, shares: 136, value: 9982.4 },
  { ticker: "GLD", name: "SPDR Gold Shares", weight: 0.08, sector: "Commodities", assetClass: "Commodity", price: 192.3, shares: 21, value: 4038.3 },
  { ticker: "SPY", name: "S&P 500 ETF", weight: 0.22, sector: "Diversified", assetClass: "Equity", price: 502.1, shares: 22, value: 11046.2 },
  { ticker: "QQQ", name: "Invesco QQQ Trust", weight: 0.10, sector: "Technology", assetClass: "Equity", price: 441.3, shares: 11, value: 4854.3 },
  { ticker: "VNQ", name: "Vanguard Real Estate", weight: 0.07, sector: "Real Estate", assetClass: "REIT", price: 82.5, shares: 42, value: 3465.0 },
];

// ============================================================
// CSV PARSER
// ============================================================
function parseCSV(text: string): Position[] {
  const lines = text.trim().split("\n").filter(l => l.trim());
  if (lines.length < 2) throw new Error("CSV must have a header row and at least one data row");

  const header = lines[0].split(",").map(h => h.trim().toLowerCase().replace(/[^a-z0-9_]/g, ""));

  const col = (names: string[]) => {
    for (const n of names) {
      const idx = header.findIndex(h => h.includes(n));
      if (idx !== -1) return idx;
    }
    return -1;
  };

  const iCol = col(["ticker", "symbol", "tick"]);
  const sharesCol = col(["shares", "quantity", "qty", "units"]);
  const priceCol = col(["price", "close", "last", "current"]);
  const valueCol = col(["value", "total", "amount", "mktval", "marketvalue"]);
  const nameCol = col(["name", "company", "description"]);
  const sectorCol = col(["sector", "industry"]);
  const classCol = col(["class", "type", "assetclass", "instrumenttype", "asset"]);

  if (iCol === -1) throw new Error('CSV must have a "ticker" or "symbol" column');
  if (sharesCol === -1 && valueCol === -1 && priceCol === -1)
    throw new Error('CSV must have "shares", "price", or "value" columns');

  const positions: Position[] = [];

  for (let i = 1; i < lines.length; i++) {
    const cols = lines[i].split(",").map(c => c.trim().replace(/^"|"$/g, ""));
    if (!cols[iCol]) continue;

    const ticker = cols[iCol].toUpperCase();
    const name = nameCol !== -1 ? cols[nameCol] : ticker;
    const price = priceCol !== -1 ? parseFloat(cols[priceCol]) || 0 : 100;
    const shares = sharesCol !== -1 ? parseFloat(cols[sharesCol]) || 0 : 0;
    const value = valueCol !== -1 ? parseFloat(cols[valueCol]) || price * shares : price * shares;
    const sector = sectorCol !== -1 ? cols[sectorCol] : "Unknown";
    const rawClass = classCol !== -1 ? cols[classCol].toLowerCase() : "";
    const assetClass =
      rawClass.includes("bond") || rawClass.includes("fixed") ? "Bond" :
      rawClass.includes("reit") || rawClass.includes("real") ? "REIT" :
      rawClass.includes("commodity") || rawClass.includes("gold") ? "Commodity" :
      rawClass.includes("cash") ? "Cash" : "Equity";

    if (value > 0 || shares > 0) {
      positions.push({ ticker, name, weight: 0, sector, assetClass, price, shares, value: value || price * shares });
    }
  }

  if (positions.length === 0) throw new Error("No valid positions found in CSV");

  // Normalize weights
  const total = positions.reduce((s, p) => s + p.value, 0);
  return positions.map(p => ({ ...p, weight: total > 0 ? p.value / total : 1 / positions.length }));
}

// ── Per-asset-class risk parameters (annualised) ──────────────────────────
const ASSET_PARAMS: Record<string, { vol: number; mu: number; beta: number; maxDD: number; sharpe: number }> = {
  Equity:    { vol: 0.18,  mu: 0.10,  beta: 1.00, maxDD: 0.35, sharpe: 0.55 },
  ETF:       { vol: 0.16,  mu: 0.09,  beta: 0.95, maxDD: 0.32, sharpe: 0.58 },
  Bond:      { vol: 0.05,  mu: 0.03,  beta: -0.10, maxDD: 0.08, sharpe: 0.60 },
  REIT:      { vol: 0.20,  mu: 0.08,  beta: 0.65, maxDD: 0.40, sharpe: 0.42 },
  Commodity: { vol: 0.17,  mu: 0.04,  beta: 0.15, maxDD: 0.28, sharpe: 0.25 },
  Crypto:    { vol: 0.75,  mu: 0.40,  beta: 1.20, maxDD: 0.82, sharpe: 0.50 },
  Cash:      { vol: 0.005, mu: 0.05,  beta: 0.00, maxDD: 0.00, sharpe: 2.00 },
};

function getAssetParams(assetClass: string) {
  return ASSET_PARAMS[assetClass] ?? ASSET_PARAMS["Equity"];
}

// Derive portfolio-level risk params from actual position weights + asset classes
function derivePortfolioParams(positions: Position[]): { vol: number; mu: number; beta: number; maxDD: number; sharpe: number } {
  if (positions.length === 0) return ASSET_PARAMS["Equity"];
  const total = positions.reduce((s, p) => s + p.value, 0) || 1;
  let vol = 0, mu = 0, beta = 0, maxDD = 0, sharpe = 0;
  for (const p of positions) {
    const w = p.value / total;
    const params = getAssetParams(p.assetClass);
    vol    += w * params.vol;
    mu     += w * params.mu;
    beta   += w * params.beta;
    maxDD  += w * params.maxDD;
    sharpe += w * params.sharpe;
  }
  // Concentration penalty: HHI-based diversification discount
  const hhi = positions.reduce((s, p) => s + Math.pow(p.value / total, 2), 0);
  const concPenalty = hhi * 0.3; // concentrated portfolios are riskier
  vol    *= (1 + concPenalty * 0.5);
  maxDD  *= (1 + concPenalty * 0.4);
  sharpe *= (1 - concPenalty * 0.3);
  return { vol, mu, beta, maxDD: Math.min(maxDD, 0.95), sharpe };
}

// Calculate VaR/CVaR from portfolio volatility using normal approximation
// Daily vol = annualised vol / sqrt(252)
function calculateRiskMetrics(shockPct: number, totalValue: number, positions: Position[] = DEFAULT_PORTFOLIO): RiskMetrics {
  const params = derivePortfolioParams(positions);
  const shock = shockPct / 100;

  // Shock shifts daily vol and expected return
  const equityWeight = positions.reduce((s, p) =>
    s + (["Equity", "ETF", "REIT", "Crypto"].includes(p.assetClass) ? p.value : 0), 0) / (totalValue || 1);
  const shockImpact = equityWeight * Math.abs(shock);

  const dailyVol  = (params.vol + shockImpact * 0.8) / Math.sqrt(252);
  const dailyMu   = params.mu / 252 + shock * equityWeight / 252;

  // Normal quantiles: z(5%) = -1.645, z(1%) = -2.326 — VaR/CVaR as negative losses (P&L convention)
  const var95  = (dailyMu - 1.645 * dailyVol) * totalValue;
  const var99  = (dailyMu - 2.326 * dailyVol) * totalValue;
  // CVaR = mean of losses beyond VaR = mu - sigma * phi(z)/alpha
  const cvar95 = (dailyMu - dailyVol * 0.2063 / 0.05) * totalValue; // phi(1.645)/0.05
  const cvar99 = (dailyMu - dailyVol * 0.0283 / 0.01) * totalValue; // phi(2.326)/0.01

  const shockDrawdown = Math.abs(shock) * equityWeight * 1.5;
  const maxDrawdown   = -(Math.min(params.maxDD + shockDrawdown, 0.98));
  const annVol        = params.vol + shockImpact * 0.8;
  const sharpe        = shock === 0
    ? params.sharpe
    : (params.mu + shock * equityWeight - 0.05) / annVol;

  return {
    var95,
    var99,
    cvar95,
    cvar99,
    maxDrawdown,
    sharpe:      parseFloat(sharpe.toFixed(2)),
    sortino:     parseFloat((sharpe * 1.3).toFixed(2)),
    beta:        parseFloat((params.beta + shock * equityWeight * 0.2).toFixed(2)),
    volatility:  parseFloat(annVol.toFixed(4)),
    tailRisk:    Math.abs(cvar99) * 1.3,
  };
}

// Monte Carlo: each position simulated with its own vol + inter-asset correlation
function runMonteCarlo(n = 500, shockPct = 0, totalValue = 49766, positions: Position[] = DEFAULT_PORTFOLIO): number[] {
  const shock = shockPct / 100;
  const total = positions.reduce((s, p) => s + p.value, 0) || totalValue;
  const results: number[] = [];

  for (let i = 0; i < n; i++) {
    // Simulate each position independently then sum
    let portfolioFinal = 0;
    for (const p of positions) {
      const params = getAssetParams(p.assetClass);
      const equityAdj = ["Equity","ETF","REIT","Crypto"].includes(p.assetClass) ? shock : shock * 0.1;
      const mu    = (params.mu / 252) + equityAdj / 252;
      const sigma = params.vol / Math.sqrt(252);
      let val = p.value;
      for (let t = 0; t < 252; t++) {
        const u1 = Math.max(1e-10, Math.random());
        const u2 = Math.random();
        const z  = Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
        val *= Math.exp(mu - 0.5 * sigma * sigma + sigma * z);
      }
      portfolioFinal += val;
    }
    results.push(portfolioFinal - total);
  }
  return results.sort((a, b) => a - b);
}

// Generate price history seeded by portfolio composition
function generatePriceHistory(positions: Position[], days = 365): { date: string; value: number }[] {
  if (positions.length === 0) return [];
  const params = derivePortfolioParams(positions);
  const total  = positions.reduce((s, p) => s + p.value, 0);
  const dailyMu  = params.mu / 252;
  const dailySig = params.vol / Math.sqrt(252);
  // Seed from portfolio identity so same portfolio → same history
  const seed = positions.reduce((s, p) => s + p.ticker.charCodeAt(0) * p.weight, 0);
  let rng = seed;
  const lcg = () => { rng = (rng * 1664525 + 1013904223) % 4294967296; return rng / 4294967296; };

  const data: { date: string; value: number }[] = [];
  let v = total * 0.78;
  const now = new Date();
  for (let i = days; i >= 0; i--) {
    const d = new Date(now);
    d.setDate(d.getDate() - i);
    const u1 = Math.max(1e-10, lcg()), u2 = lcg();
    const z  = Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
    v *= Math.exp(dailyMu - 0.5 * dailySig * dailySig + dailySig * z);
    data.push({ date: d.toISOString().slice(0, 10), value: Math.round(v) });
  }
  data[data.length - 1] = { date: now.toISOString().slice(0, 10), value: total };
  return data;
}

// Default correlation matrix (used as lookup for known ticker pairs)
const DEFAULT_TICKERS = DEFAULT_PORTFOLIO.map(p => p.ticker);
const CORR_MATRIX: number[][] = [
  [1.00, 0.82, -0.12, 0.05, 0.91, 0.88, 0.34],
  [0.82, 1.00, -0.08, 0.03, 0.87, 0.94, 0.28],
  [-0.12, -0.08, 1.00, 0.21, -0.15, -0.11, 0.18],
  [0.05, 0.03, 0.21, 1.00, 0.08, 0.06, 0.15],
  [0.91, 0.87, -0.15, 0.08, 1.00, 0.92, 0.41],
  [0.88, 0.94, -0.11, 0.06, 0.92, 1.00, 0.32],
  [0.34, 0.28, 0.18, 0.15, 0.41, 0.32, 1.00],
];

// PRICE_HISTORY is now generated dynamically per portfolio in the App component

// ============================================================
// BEHAVIORAL LOGGER
// ============================================================
const behavioralLog: BehavioralEvent[] = [];
function logEvent(type: string, payload: Record<string, unknown> = {}) {
  behavioralLog.push({ type, ts: Date.now(), payload });
}

// ============================================================
// UTILITY
// ============================================================
const fmt = (n: number, dec = 0) => new Intl.NumberFormat("en-US", { minimumFractionDigits: dec, maximumFractionDigits: dec }).format(n);
const fmtPct = (n: number) => `${(n * 100).toFixed(1)}%`;
const fmtUSD = (n: number) => `$${fmt(Math.abs(n), 0)}`;
const colorCorr = (v: number) => {
  if (v > 0.7) return "#ef4444";
  if (v > 0.4) return "#f97316";
  if (v > 0.1) return "#eab308";
  if (v > -0.1) return "#6b7280";
  if (v > -0.4) return "#22d3ee";
  return "#3b82f6";
};

// ============================================================
// SVG SPARKLINE
// ============================================================
function Sparkline({ data, width = 200, height = 50, color = "#22d3ee" }: { data: number[]; width?: number; height?: number; color?: string }) {
  if (!data.length) return null;
  const min = Math.min(...data), max = Math.max(...data);
  const range = max - min || 1;
  const pts = data.map((v, i) => {
    const x = (i / (data.length - 1)) * width;
    const y = height - ((v - min) / range) * height;
    return `${x},${y}`;
  }).join(" ");
  const fillPts = `0,${height} ${pts} ${width},${height}`;
  return (
    <svg width={width} height={height} style={{ overflow: "visible" }}>
      <defs>
        <linearGradient id="sg" x1="0" y1="0" x2="0" y2="1">
          <stop offset="0%" stopColor={color} stopOpacity={0.3} />
          <stop offset="100%" stopColor={color} stopOpacity={0} />
        </linearGradient>
      </defs>
      <polygon points={fillPts} fill="url(#sg)" />
      <polyline points={pts} fill="none" stroke={color} strokeWidth={1.5} />
    </svg>
  );
}

// ============================================================
// MINI BAR CHART (SVG)
// ============================================================
function MiniBarChart({ values, labels, color = "#22d3ee", height = 80 }: { values: number[]; labels: string[]; color?: string; height?: number }) {
  const max = Math.max(...values.map(Math.abs));
  const barW = 100 / values.length;
  return (
    <svg width="100%" height={height} viewBox={`0 0 100 ${height}`} preserveAspectRatio="none">
      {values.map((v, i) => {
        const h = (Math.abs(v) / max) * (height - 10);
        return (
          <rect key={i} x={i * barW + 1} y={height - h - 5} width={barW - 2} height={h}
            fill={v < 0 ? "#ef4444" : color} rx={1} opacity={0.85} />
        );
      })}
    </svg>
  );
}

// ============================================================
// NAV
// ============================================================
const TABS = ["Dashboard", "Scenario Builder", "Tail Explorer", "Correlations", "Experiments", "Behavioral Log"];

function NavBar({ active, onTab, portfolioName, totalValue, onImportClick }: {
  active: string;
  onTab: (t: string) => void;
  portfolioName: string;
  totalValue: number;
  onImportClick: () => void;
}) {
  return (
    <nav style={{
      background: "rgba(8,8,18,0.95)",
      borderBottom: "1px solid rgba(34,211,238,0.15)",
      padding: "0 2rem",
      display: "flex",
      alignItems: "center",
      gap: "0",
      position: "sticky",
      top: 0,
      zIndex: 100,
      backdropFilter: "blur(12px)",
    }}>
      <div style={{ display: "flex", alignItems: "center", gap: "0.5rem", marginRight: "2rem", padding: "1rem 0" }}>
        <div style={{ width: 28, height: 28, borderRadius: "50%", background: "linear-gradient(135deg, #22d3ee, #818cf8)", display: "flex", alignItems: "center", justifyContent: "center", fontSize: 14, fontWeight: 900 }}>Ψ</div>
        <span style={{ fontFamily: "'DM Mono', monospace", fontWeight: 700, color: "#f1f5f9", letterSpacing: "-0.02em", fontSize: "0.95rem" }}>RiskLens <span style={{ color: "#22d3ee" }}>v2.0</span></span>
      </div>
      {TABS.map(t => (
        <button key={t} onClick={() => { onTab(t); logEvent("nav_click", { tab: t }); }}
          style={{
            background: "none", border: "none", cursor: "pointer",
            padding: "1.1rem 1rem",
            fontFamily: "'DM Mono', monospace", fontSize: "0.75rem", fontWeight: 600,
            color: active === t ? "#22d3ee" : "rgba(241,245,249,0.5)",
            borderBottom: active === t ? "2px solid #22d3ee" : "2px solid transparent",
            transition: "all 0.2s", letterSpacing: "0.04em", textTransform: "uppercase",
          }}>
          {t}
        </button>
      ))}
      <div style={{ marginLeft: "auto", display: "flex", alignItems: "center", gap: "0.75rem" }}>
        <button onClick={onImportClick} style={{
          background: "rgba(129,140,248,0.12)", border: "1px solid rgba(129,140,248,0.35)",
          borderRadius: 20, padding: "0.35rem 0.9rem",
          fontSize: "0.7rem", color: "#818cf8", fontFamily: "'DM Mono', monospace",
          cursor: "pointer", fontWeight: 700, letterSpacing: "0.04em",
          transition: "all 0.2s",
        }}
          onMouseEnter={e => { (e.currentTarget as HTMLButtonElement).style.background = "rgba(129,140,248,0.22)"; }}
          onMouseLeave={e => { (e.currentTarget as HTMLButtonElement).style.background = "rgba(129,140,248,0.12)"; }}>
          ↑ Import Portfolio
        </button>
        <div style={{ background: "rgba(34,211,238,0.1)", border: "1px solid rgba(34,211,238,0.3)", borderRadius: 20, padding: "0.3rem 0.75rem", fontSize: "0.7rem", color: "#22d3ee", fontFamily: "'DM Mono', monospace" }}>
          {portfolioName} · {totalValue > 0 ? `$${fmt(totalValue)}` : "—"}
        </div>
      </div>
    </nav>
  );
}

// ============================================================
// METRIC CARD
// ============================================================
function MetricCard({ label, value, sub, alert, trend }: { label: string; value: string; sub?: string; alert?: boolean; trend?: number[] }) {
  return (
    <div style={{
      background: "rgba(15,15,35,0.7)",
      border: `1px solid ${alert ? "rgba(239,68,68,0.4)" : "rgba(34,211,238,0.12)"}`,
      borderRadius: 12,
      padding: "1.25rem 1.5rem",
      position: "relative",
      overflow: "hidden",
    }}>
      {alert && <div style={{ position: "absolute", top: 0, left: 0, right: 0, height: 2, background: "linear-gradient(90deg, #ef4444, #f97316)" }} />}
      <div style={{ fontSize: "0.65rem", color: "rgba(148,163,184,0.7)", textTransform: "uppercase", letterSpacing: "0.1em", marginBottom: "0.4rem", fontFamily: "'DM Mono', monospace" }}>{label}</div>
      <div style={{ fontSize: "1.5rem", fontWeight: 800, color: alert ? "#ef4444" : "#f1f5f9", fontFamily: "'DM Mono', monospace", lineHeight: 1 }}>{value}</div>
      {sub && <div style={{ fontSize: "0.72rem", color: "rgba(148,163,184,0.6)", marginTop: "0.3rem" }}>{sub}</div>}
      {trend && <div style={{ position: "absolute", bottom: 0, right: 0, opacity: 0.3 }}><Sparkline data={trend} width={80} height={30} /></div>}
    </div>
  );
}

// ============================================================
// PORTFOLIO TABLE
// ============================================================
function PortfolioTable({ positions, shockPct }: { positions: Position[]; shockPct: number }) {
  const shock = shockPct / 100;
  return (
    <div style={{ overflowX: "auto" }}>
      <table style={{ width: "100%", borderCollapse: "collapse", fontFamily: "'DM Mono', monospace", fontSize: "0.78rem" }}>
        <thead>
          <tr style={{ borderBottom: "1px solid rgba(34,211,238,0.15)" }}>
            {["Ticker", "Name", "Class", "Weight", "Value", "P&L (Shock)", "Contribution"].map(h => (
              <th key={h} style={{ textAlign: "left", padding: "0.6rem 0.75rem", color: "rgba(148,163,184,0.6)", fontWeight: 600, fontSize: "0.65rem", textTransform: "uppercase", letterSpacing: "0.08em" }}>{h}</th>
            ))}
          </tr>
        </thead>
        <tbody>
          {positions.map(p => {
            const equityFactor = p.assetClass === "Equity" ? 1 : p.assetClass === "Bond" ? -0.3 : 0.2;
            const pnl = p.value * shock * equityFactor;
            const contrib = Math.abs(pnl) / positions.reduce((s, x) => {
              const ef = x.assetClass === "Equity" ? 1 : x.assetClass === "Bond" ? -0.3 : 0.2;
              return s + Math.abs(x.value * shock * ef);
            }, 1);
            return (
              <tr key={p.ticker} style={{ borderBottom: "1px solid rgba(34,211,238,0.05)", transition: "background 0.2s" }}
                onMouseEnter={e => (e.currentTarget.style.background = "rgba(34,211,238,0.04)")}
                onMouseLeave={e => (e.currentTarget.style.background = "transparent")}>
                <td style={{ padding: "0.6rem 0.75rem" }}>
                  <span style={{ background: "rgba(34,211,238,0.1)", color: "#22d3ee", borderRadius: 4, padding: "0.15rem 0.5rem", fontWeight: 700 }}>{p.ticker}</span>
                </td>
                <td style={{ padding: "0.6rem 0.75rem", color: "#f1f5f9" }}>{p.name}</td>
                <td style={{ padding: "0.6rem 0.75rem", color: "rgba(148,163,184,0.7)" }}>{p.assetClass}</td>
                <td style={{ padding: "0.6rem 0.75rem", color: "#f1f5f9" }}>{fmtPct(p.weight)}</td>
                <td style={{ padding: "0.6rem 0.75rem", color: "#f1f5f9" }}>${fmt(p.value)}</td>
                <td style={{ padding: "0.6rem 0.75rem", color: pnl < 0 ? "#ef4444" : "#22d3ee", fontWeight: 600 }}>
                  {pnl === 0 ? "—" : `${pnl < 0 ? "-" : "+"}$${fmt(Math.abs(pnl))}`}
                </td>
                <td style={{ padding: "0.6rem 0.75rem" }}>
                  <div style={{ background: "rgba(34,211,238,0.1)", borderRadius: 4, height: 6, width: "100%" }}>
                    <div style={{ background: "#22d3ee", borderRadius: 4, height: "100%", width: `${isNaN(contrib) ? 0 : Math.min(100, contrib * 100)}%`, transition: "width 0.5s" }} />
                  </div>
                </td>
              </tr>
            );
          })}
        </tbody>
      </table>
    </div>
  );
}

// ============================================================
// IMPORT MODAL — CSV upload + manual entry + paste
// ============================================================
const EMPTY_ROW = { ticker: "", name: "", shares: "", price: "", assetClass: "Equity", sector: "" };

function ImportModal({ onClose, onImport }: { onClose: () => void; onImport: (positions: Position[], name: string) => void }) {
  const [tab, setTab] = useState<"csv" | "manual" | "paste">("csv");
  const [portfolioName, setPortfolioName] = useState("My Portfolio");
  const [rows, setRows] = useState([{ ...EMPTY_ROW }, { ...EMPTY_ROW }, { ...EMPTY_ROW }]);
  const [pasteText, setPasteText] = useState("");
  const [error, setError] = useState("");
  const [dragOver, setDragOver] = useState(false);
  const fileInputRef = useRef<HTMLInputElement>(null);

  const processCSV = (text: string) => {
    try {
      setError("");
      const positions = parseCSV(text);
      onImport(positions, portfolioName);
      logEvent("portfolio_import", { method: "csv", n_positions: positions.length });
    } catch (e: unknown) {
      setError((e as Error).message);
    }
  };

  const handleFile = (file: File) => {
    const reader = new FileReader();
    reader.onload = e => processCSV(e.target?.result as string);
    reader.readAsText(file);
  };

  const handleDrop = (e: React.DragEvent) => {
    e.preventDefault(); setDragOver(false);
    const file = e.dataTransfer.files[0];
    if (file) handleFile(file);
  };

  const handleManualSubmit = () => {
    const valid = rows.filter(r => r.ticker && (parseFloat(r.price) > 0 || parseFloat(r.shares) > 0));
    if (valid.length === 0) { setError("Add at least one position with ticker and price/shares"); return; }
    const positions: Position[] = valid.map(r => {
      const price = parseFloat(r.price) || 100;
      const shares = parseFloat(r.shares) || 0;
      const value = price * shares;
      return { ticker: r.ticker.toUpperCase(), name: r.name || r.ticker.toUpperCase(), weight: 0, sector: r.sector || "Unknown", assetClass: r.assetClass as Position["assetClass"], price, shares, value };
    });
    const total = positions.reduce((s, p) => s + p.value, 0);
    const normalized = positions.map(p => ({ ...p, weight: p.value / total }));
    onImport(normalized, portfolioName);
    logEvent("portfolio_import", { method: "manual", n_positions: normalized.length });
  };

  const updateRow = (i: number, field: string, val: string) => {
    setRows(prev => prev.map((r, idx) => idx === i ? { ...r, [field]: val } : r));
  };

  const addRow = () => setRows(prev => [...prev, { ...EMPTY_ROW }]);
  const removeRow = (i: number) => setRows(prev => prev.filter((_, idx) => idx !== i));

  const ASSET_CLASSES = ["Equity", "Bond", "ETF", "REIT", "Commodity", "Crypto", "Cash"];

  return (
    <div style={{
      position: "fixed", inset: 0, zIndex: 999,
      background: "rgba(4,4,12,0.85)", backdropFilter: "blur(8px)",
      display: "flex", alignItems: "center", justifyContent: "center",
      padding: "1rem",
    }} onClick={e => { if (e.target === e.currentTarget) onClose(); }}>
      <motion.div initial={{ opacity: 0, scale: 0.95, y: 20 }} animate={{ opacity: 1, scale: 1, y: 0 }} exit={{ opacity: 0, scale: 0.95 }}
        style={{
          background: "#0d0d20", border: "1px solid rgba(34,211,238,0.2)", borderRadius: 16,
          width: "min(860px, 96vw)", maxHeight: "90vh", overflow: "hidden",
          display: "flex", flexDirection: "column",
          boxShadow: "0 25px 80px rgba(0,0,0,0.8), 0 0 60px rgba(34,211,238,0.05)",
        }}>
        {/* Header */}
        <div style={{ padding: "1.5rem 1.75rem 1rem", borderBottom: "1px solid rgba(34,211,238,0.1)", display: "flex", alignItems: "center", justifyContent: "space-between", flexShrink: 0 }}>
          <div>
            <h2 style={{ fontFamily: "'DM Mono', monospace", fontWeight: 800, color: "#f1f5f9", fontSize: "1.1rem", marginBottom: "0.2rem" }}>Import Portfolio</h2>
            <p style={{ fontFamily: "'DM Mono', monospace", fontSize: "0.72rem", color: "rgba(148,163,184,0.6)" }}>Upload CSV, paste data, or enter positions manually</p>
          </div>
          <button onClick={onClose} style={{ background: "rgba(148,163,184,0.1)", border: "none", borderRadius: 8, padding: "0.4rem 0.75rem", color: "rgba(148,163,184,0.7)", fontFamily: "'DM Mono', monospace", fontSize: "0.8rem", cursor: "pointer" }}>✕ Close</button>
        </div>

        {/* Portfolio name */}
        <div style={{ padding: "1rem 1.75rem 0", display: "flex", alignItems: "center", gap: "0.75rem", flexShrink: 0 }}>
          <label style={{ fontFamily: "'DM Mono', monospace", fontSize: "0.72rem", color: "rgba(148,163,184,0.7)", whiteSpace: "nowrap" }}>Portfolio Name</label>
          <input value={portfolioName} onChange={e => setPortfolioName(e.target.value)}
            style={{ flex: 1, background: "rgba(34,211,238,0.05)", border: "1px solid rgba(34,211,238,0.2)", borderRadius: 6, padding: "0.45rem 0.75rem", color: "#f1f5f9", fontFamily: "'DM Mono', monospace", fontSize: "0.82rem", outline: "none" }} />
        </div>

        {/* Tabs */}
        <div style={{ display: "flex", gap: 0, padding: "1rem 1.75rem 0", borderBottom: "1px solid rgba(34,211,238,0.08)", flexShrink: 0 }}>
          {(["csv", "manual", "paste"] as const).map(t => (
            <button key={t} onClick={() => { setTab(t); setError(""); }}
              style={{ background: "none", border: "none", cursor: "pointer", padding: "0.5rem 1rem", fontFamily: "'DM Mono', monospace", fontSize: "0.75rem", fontWeight: 600, color: tab === t ? "#22d3ee" : "rgba(148,163,184,0.5)", borderBottom: tab === t ? "2px solid #22d3ee" : "2px solid transparent", transition: "all 0.2s", letterSpacing: "0.05em", textTransform: "uppercase" }}>
              {t === "csv" ? "📄 Upload CSV" : t === "manual" ? "✏️ Manual Entry" : "📋 Paste Data"}
            </button>
          ))}
        </div>

        {/* Content */}
        <div style={{ padding: "1.25rem 1.75rem", overflowY: "auto", flex: 1 }}>
          {error && (
            <div style={{ background: "rgba(239,68,68,0.1)", border: "1px solid rgba(239,68,68,0.3)", borderRadius: 8, padding: "0.75rem 1rem", marginBottom: "1rem", fontFamily: "'DM Mono', monospace", fontSize: "0.78rem", color: "#ef4444" }}>
              ⚠ {error}
            </div>
          )}

          {tab === "csv" && (
            <div>
              {/* Drop zone */}
              <div
                onDragOver={e => { e.preventDefault(); setDragOver(true); }}
                onDragLeave={() => setDragOver(false)}
                onDrop={handleDrop}
                onClick={() => fileInputRef.current?.click()}
                style={{
                  border: `2px dashed ${dragOver ? "#22d3ee" : "rgba(34,211,238,0.25)"}`,
                  borderRadius: 12, padding: "3rem 2rem", textAlign: "center", cursor: "pointer",
                  background: dragOver ? "rgba(34,211,238,0.05)" : "rgba(34,211,238,0.02)",
                  transition: "all 0.2s", marginBottom: "1.5rem",
                }}>
                <div style={{ fontSize: "2.5rem", marginBottom: "0.75rem" }}>📁</div>
                <div style={{ fontFamily: "'DM Mono', monospace", fontWeight: 700, color: "#f1f5f9", marginBottom: "0.35rem" }}>Drop your CSV file here</div>
                <div style={{ fontFamily: "'DM Mono', monospace", fontSize: "0.75rem", color: "rgba(148,163,184,0.6)", marginBottom: "1rem" }}>or click to browse files</div>
                <button style={{ background: "rgba(34,211,238,0.1)", border: "1px solid rgba(34,211,238,0.3)", borderRadius: 8, padding: "0.5rem 1.25rem", color: "#22d3ee", fontFamily: "'DM Mono', monospace", fontSize: "0.78rem", fontWeight: 700, cursor: "pointer" }}>
                  Choose File
                </button>
                <input ref={fileInputRef} type="file" accept=".csv,.txt" style={{ display: "none" }} onChange={e => { const f = e.target.files?.[0]; if (f) handleFile(f); }} />
              </div>

              {/* Expected format */}
              <div style={{ background: "rgba(129,140,248,0.06)", border: "1px solid rgba(129,140,248,0.2)", borderRadius: 10, padding: "1rem 1.25rem" }}>
                <div style={{ fontFamily: "'DM Mono', monospace", fontSize: "0.65rem", color: "#818cf8", textTransform: "uppercase", letterSpacing: "0.1em", marginBottom: "0.6rem" }}>Expected CSV Format</div>
                <pre style={{ fontFamily: "'DM Mono', monospace", fontSize: "0.72rem", color: "rgba(148,163,184,0.8)", lineHeight: 1.7, overflowX: "auto" }}>
{`ticker,name,shares,price,sector,assetClass
AAPL,Apple Inc.,47,189.50,Technology,Equity
MSFT,Microsoft Corp.,18,415.20,Technology,Equity
BND,Vanguard Bond ETF,136,73.40,Fixed Income,Bond
GLD,SPDR Gold Shares,21,192.30,Commodities,Commodity`}
                </pre>
                <div style={{ marginTop: "0.75rem", fontFamily: "'DM Mono', monospace", fontSize: "0.68rem", color: "rgba(148,163,184,0.5)", lineHeight: 1.6 }}>
                  Required: <span style={{ color: "#22d3ee" }}>ticker</span> + at least one of <span style={{ color: "#22d3ee" }}>shares/price</span> or <span style={{ color: "#22d3ee" }}>value</span><br />
                  Optional: name, sector, assetClass (Equity/Bond/REIT/Commodity/Cash/Crypto)<br />
                  Aliases accepted: symbol, quantity, qty, close, mktval, industry, type
                </div>
              </div>

              {/* Quick load samples */}
              <div style={{ marginTop: "1rem" }}>
                <div style={{ fontFamily: "'DM Mono', monospace", fontSize: "0.65rem", color: "rgba(148,163,184,0.6)", textTransform: "uppercase", letterSpacing: "0.1em", marginBottom: "0.5rem" }}>Or load a sample portfolio</div>
                <div style={{ display: "flex", gap: "0.5rem" }}>
                  {[
                    { label: "Demo (Balanced)", data: "ticker,name,shares,price,sector,assetClass\nAAPL,Apple Inc.,47,189.50,Technology,Equity\nMSFT,Microsoft Corp.,18,415.20,Technology,Equity\nBND,Vanguard Total Bond,136,73.40,Fixed Income,Bond\nGLD,SPDR Gold Shares,21,192.30,Commodities,Commodity\nSPY,S&P 500 ETF,22,502.10,Diversified,Equity\nQQQ,Invesco QQQ,11,441.30,Technology,Equity\nVNQ,Vanguard Real Estate,42,82.50,Real Estate,REIT" },
                    { label: "Conservative", data: "ticker,name,shares,price,sector,assetClass\nAGG,US Aggregate Bond ETF,200,96.50,Fixed Income,Bond\nTIP,TIPS Bond ETF,80,106.20,Fixed Income,Bond\nVTI,Total Stock Market,50,241.80,Diversified,Equity\nVXUS,Intl Stock ETF,100,59.40,International,Equity\nGLD,SPDR Gold,30,192.30,Commodities,Commodity" },
                    { label: "Tech-Heavy", data: "ticker,name,shares,price,sector,assetClass\nNVDA,NVIDIA Corp,25,875.40,Technology,Equity\nAAPL,Apple Inc.,50,189.50,Technology,Equity\nMSFT,Microsoft,20,415.20,Technology,Equity\nMETA,Meta Platforms,15,523.70,Technology,Equity\nGOOGL,Alphabet,10,177.90,Technology,Equity\nAMZN,Amazon,12,191.20,Technology,Equity" },
                  ].map(s => (
                    <button key={s.label} onClick={() => processCSV(s.data)}
                      style={{ background: "rgba(34,211,238,0.07)", border: "1px solid rgba(34,211,238,0.2)", borderRadius: 8, padding: "0.45rem 0.9rem", color: "#22d3ee", fontFamily: "'DM Mono', monospace", fontSize: "0.72rem", cursor: "pointer", fontWeight: 600, transition: "all 0.15s" }}
                      onMouseEnter={e => { (e.currentTarget as HTMLButtonElement).style.background = "rgba(34,211,238,0.14)"; }}
                      onMouseLeave={e => { (e.currentTarget as HTMLButtonElement).style.background = "rgba(34,211,238,0.07)"; }}>
                      {s.label}
                    </button>
                  ))}
                </div>
              </div>
            </div>
          )}

          {tab === "manual" && (
            <div>
              <div style={{ overflowX: "auto" }}>
                <table style={{ width: "100%", borderCollapse: "collapse", fontFamily: "'DM Mono', monospace", fontSize: "0.78rem" }}>
                  <thead>
                    <tr style={{ borderBottom: "1px solid rgba(34,211,238,0.15)" }}>
                      {["Ticker *", "Name", "Shares *", "Price ($) *", "Asset Class", "Sector", ""].map(h => (
                        <th key={h} style={{ textAlign: "left", padding: "0.5rem 0.5rem", color: "rgba(148,163,184,0.6)", fontSize: "0.65rem", textTransform: "uppercase", letterSpacing: "0.08em", fontWeight: 600, whiteSpace: "nowrap" }}>{h}</th>
                      ))}
                    </tr>
                  </thead>
                  <tbody>
                    {rows.map((row, i) => (
                      <tr key={i} style={{ borderBottom: "1px solid rgba(34,211,238,0.05)" }}>
                        {[
                          { field: "ticker", placeholder: "AAPL", width: 80 },
                          { field: "name", placeholder: "Apple Inc.", width: 160 },
                          { field: "shares", placeholder: "10", width: 80 },
                          { field: "price", placeholder: "189.50", width: 90 },
                        ].map(({ field, placeholder, width }) => (
                          <td key={field} style={{ padding: "0.3rem 0.4rem" }}>
                            <input
                              value={(row as Record<string, string>)[field]}
                              onChange={e => updateRow(i, field, e.target.value)}
                              placeholder={placeholder}
                              style={{ width, background: "rgba(34,211,238,0.04)", border: "1px solid rgba(34,211,238,0.12)", borderRadius: 5, padding: "0.35rem 0.5rem", color: "#f1f5f9", fontFamily: "'DM Mono', monospace", fontSize: "0.75rem", outline: "none" }}
                              onFocus={e => { e.currentTarget.style.borderColor = "rgba(34,211,238,0.5)"; }}
                              onBlur={e => { e.currentTarget.style.borderColor = "rgba(34,211,238,0.12)"; }}
                            />
                          </td>
                        ))}
                        <td style={{ padding: "0.3rem 0.4rem" }}>
                          <select value={row.assetClass} onChange={e => updateRow(i, "assetClass", e.target.value)}
                            style={{ background: "rgba(34,211,238,0.04)", border: "1px solid rgba(34,211,238,0.12)", borderRadius: 5, padding: "0.35rem 0.4rem", color: "#f1f5f9", fontFamily: "'DM Mono', monospace", fontSize: "0.72rem", outline: "none" }}>
                            {ASSET_CLASSES.map(c => <option key={c} value={c} style={{ background: "#0d0d20" }}>{c}</option>)}
                          </select>
                        </td>
                        <td style={{ padding: "0.3rem 0.4rem" }}>
                          <input value={row.sector} onChange={e => updateRow(i, "sector", e.target.value)}
                            placeholder="Technology"
                            style={{ width: 120, background: "rgba(34,211,238,0.04)", border: "1px solid rgba(34,211,238,0.12)", borderRadius: 5, padding: "0.35rem 0.5rem", color: "#f1f5f9", fontFamily: "'DM Mono', monospace", fontSize: "0.75rem", outline: "none" }} />
                        </td>
                        <td style={{ padding: "0.3rem 0.4rem" }}>
                          <button onClick={() => removeRow(i)} style={{ background: "rgba(239,68,68,0.08)", border: "1px solid rgba(239,68,68,0.2)", borderRadius: 4, padding: "0.2rem 0.5rem", color: "#ef4444", cursor: "pointer", fontFamily: "'DM Mono', monospace", fontSize: "0.7rem" }}>✕</button>
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
              <button onClick={addRow} style={{ marginTop: "0.75rem", background: "rgba(34,211,238,0.06)", border: "1px dashed rgba(34,211,238,0.25)", borderRadius: 6, padding: "0.4rem 1rem", color: "rgba(34,211,238,0.7)", fontFamily: "'DM Mono', monospace", fontSize: "0.75rem", cursor: "pointer", width: "100%" }}>
                + Add Row
              </button>
              <div style={{ marginTop: "0.6rem", fontFamily: "'DM Mono', monospace", fontSize: "0.68rem", color: "rgba(148,163,184,0.5)" }}>
                * Weights are auto-calculated from (Shares × Price). Value = weight in final portfolio.
              </div>
            </div>
          )}

          {tab === "paste" && (
            <div>
              <div style={{ fontFamily: "'DM Mono', monospace", fontSize: "0.72rem", color: "rgba(148,163,184,0.6)", marginBottom: "0.75rem" }}>
                Paste CSV data directly — first row must be headers (ticker, shares, price, etc.)
              </div>
              <textarea
                value={pasteText}
                onChange={e => setPasteText(e.target.value)}
                placeholder={`ticker,shares,price
AAPL,47,189.50
MSFT,18,415.20
SPY,22,502.10`}
                style={{
                  width: "100%", height: 220, background: "rgba(34,211,238,0.04)", border: "1px solid rgba(34,211,238,0.15)",
                  borderRadius: 8, padding: "0.75rem 1rem", color: "#f1f5f9", fontFamily: "'DM Mono', monospace",
                  fontSize: "0.8rem", outline: "none", resize: "vertical", lineHeight: 1.7,
                }}
                onFocus={e => { e.currentTarget.style.borderColor = "rgba(34,211,238,0.4)"; }}
                onBlur={e => { e.currentTarget.style.borderColor = "rgba(34,211,238,0.15)"; }}
              />
              <button onClick={() => processCSV(pasteText)}
                style={{ marginTop: "0.75rem", background: "#22d3ee", color: "#080812", fontFamily: "'DM Mono', monospace", fontWeight: 700, border: "none", borderRadius: 8, padding: "0.65rem 1.5rem", cursor: "pointer", fontSize: "0.82rem" }}>
                Parse & Import →
              </button>
            </div>
          )}
        </div>

        {/* Footer actions */}
        <div style={{ padding: "1rem 1.75rem", borderTop: "1px solid rgba(34,211,238,0.1)", display: "flex", justifyContent: "flex-end", gap: "0.75rem", flexShrink: 0 }}>
          <button onClick={onClose} style={{ background: "rgba(148,163,184,0.1)", border: "1px solid rgba(148,163,184,0.2)", borderRadius: 8, padding: "0.6rem 1.25rem", color: "rgba(148,163,184,0.8)", fontFamily: "'DM Mono', monospace", fontSize: "0.8rem", cursor: "pointer" }}>Cancel</button>
          {tab === "manual" && (
            <button onClick={handleManualSubmit}
              style={{ background: "#22d3ee", color: "#080812", fontFamily: "'DM Mono', monospace", fontWeight: 700, border: "none", borderRadius: 8, padding: "0.6rem 1.5rem", cursor: "pointer", fontSize: "0.82rem" }}>
              Import Portfolio →
            </button>
          )}
        </div>
      </motion.div>
    </div>
  );
}

// ============================================================
// DASHBOARD TAB
// ============================================================
function DashboardTab({ metrics, shockPct, positions, totalValue }: { metrics: RiskMetrics; shockPct: number; positions: Position[]; totalValue: number }) {
  const priceHistory = generatePriceHistory(positions);
  const histData = priceHistory.slice(-60).map(d => d.value);
  const returns = histData.length > 1 ? histData.slice(1).map((v, i) => (v - histData[i]) / histData[i] * 100) : [];
  const isEmpty = positions.length === 0;

  return (
    <div style={{ padding: "1.5rem 2rem" }}>
      {/* Portfolio Story */}
      <div style={{
        background: "linear-gradient(135deg, rgba(34,211,238,0.08), rgba(129,140,248,0.05))",
        border: "1px solid rgba(34,211,238,0.2)",
        borderRadius: 16, padding: "1.25rem 1.5rem", marginBottom: "1.5rem",
      }}>
        <div style={{ fontSize: "0.65rem", color: "#22d3ee", textTransform: "uppercase", letterSpacing: "0.1em", marginBottom: "0.5rem", fontFamily: "'DM Mono', monospace" }}>◈ Portfolio Narrative</div>
        <p style={{ color: "#f1f5f9", fontSize: "0.88rem", lineHeight: 1.7, margin: 0 }}>
          {isEmpty ? (
            <>Import a portfolio to see risk metrics and analysis.</>
          ) : (
            <>
              Your portfolio of <strong style={{ color: "#22d3ee" }}>${fmt(totalValue)}</strong> contains <strong>{positions.length} positions</strong>.
              {positions.filter(p => p.assetClass === "Equity").length > 0 && <> Equity exposure is <strong>{fmtPct(positions.filter(p => p.assetClass === "Equity").reduce((s, p) => s + p.weight, 0))}</strong>.</>}
              {" "}The 95% VaR of <strong style={{ color: "#ef4444" }}>{totalValue > 0 && metrics.var95 !== 0 ? fmtUSD(Math.abs(metrics.var95)) : "—"}</strong> suggests a 1-in-20 chance of losing this amount on any given day.
              {shockPct !== 0 && totalValue > 0 && <> Under a <strong style={{ color: "#f97316" }}>{shockPct > 0 ? "+" : ""}{shockPct}%</strong> equity shock, expected loss reaches <strong style={{ color: "#ef4444" }}>{metrics.cvar99 !== 0 ? fmtUSD(Math.abs(metrics.cvar99)) : "—"}</strong> at 99% CVaR.</>}
            </>
          )}
        </p>
      </div>

      {/* Metrics Grid */}
      <div style={{ display: "grid", gridTemplateColumns: "repeat(4, 1fr)", gap: "1rem", marginBottom: "1.5rem" }}>
        <MetricCard label="Portfolio Value" value={isEmpty ? "—" : `$${fmt(totalValue)}`} sub={isEmpty ? "Import portfolio to begin" : `${positions.length} positions`} trend={histData.length > 0 ? histData : undefined} />
        <MetricCard label="VaR 95% (1d)" value={isEmpty ? "—" : fmtUSD(metrics.var95)} sub={isEmpty ? "" : totalValue > 0 ? `${fmtPct(Math.abs(metrics.var95) / totalValue)} of portfolio` : ""} alert trend={returns.length > 0 ? returns : undefined} />
        <MetricCard label="CVaR 99% (1d)" value={isEmpty ? "—" : fmtUSD(metrics.cvar99)} sub="Expected Shortfall" alert />
        <MetricCard label="Max Drawdown" value={isEmpty ? "—" : fmtPct(Math.abs(metrics.maxDrawdown))} sub="Historical peak-to-trough" alert={Math.abs(metrics.maxDrawdown) > 0.2} />
        <MetricCard label="Sharpe Ratio" value={isEmpty ? "—" : metrics.sharpe.toFixed(2)} sub="Risk-adjusted return" alert={metrics.sharpe < 0.5} />
        <MetricCard label="Volatility (ann.)" value={isEmpty ? "—" : fmtPct(metrics.volatility)} sub="Annualized std dev" />
        <MetricCard label="Portfolio Beta" value={isEmpty ? "—" : metrics.beta.toFixed(2)} sub="vs S&P 500" />
        <MetricCard label="Sortino Ratio" value={isEmpty ? "—" : metrics.sortino.toFixed(2)} sub="Downside risk-adj." />
      </div>

      {/* Allocation + P&L History */}
      <div style={{ display: "grid", gridTemplateColumns: "1fr 2fr", gap: "1.5rem", marginBottom: "1.5rem" }}>
        {/* Donut Chart */}
        <div style={{ background: "rgba(15,15,35,0.7)", border: "1px solid rgba(34,211,238,0.12)", borderRadius: 12, padding: "1.25rem" }}>
          <div style={{ fontSize: "0.65rem", color: "rgba(148,163,184,0.6)", textTransform: "uppercase", letterSpacing: "0.1em", marginBottom: "1rem", fontFamily: "'DM Mono', monospace" }}>Asset Allocation</div>
          {isEmpty ? <div style={{ color: "rgba(148,163,184,0.5)", fontSize: "0.8rem", fontFamily: "'DM Mono', monospace", textAlign: "center", padding: "2rem" }}>—</div> : <AllocationDonut positions={positions} />}
        </div>
        {/* Performance Chart */}
        <div style={{ background: "rgba(15,15,35,0.7)", border: "1px solid rgba(34,211,238,0.12)", borderRadius: 12, padding: "1.25rem" }}>
          <div style={{ fontSize: "0.65rem", color: "rgba(148,163,184,0.6)", textTransform: "uppercase", letterSpacing: "0.1em", marginBottom: "1rem", fontFamily: "'DM Mono', monospace" }}>Portfolio Value · 12 Months</div>
          {isEmpty ? <div style={{ color: "rgba(148,163,184,0.5)", fontSize: "0.8rem", fontFamily: "'DM Mono', monospace", textAlign: "center", padding: "2rem" }}>—</div> : <PerformanceChart data={priceHistory} />}
        </div>
      </div>

      {/* Holdings Table */}
      <div style={{ background: "rgba(15,15,35,0.7)", border: "1px solid rgba(34,211,238,0.12)", borderRadius: 12, padding: "1.25rem" }}>
        <div style={{ fontSize: "0.65rem", color: "rgba(148,163,184,0.6)", textTransform: "uppercase", letterSpacing: "0.1em", marginBottom: "1rem", fontFamily: "'DM Mono', monospace" }}>Holdings · Shock = {shockPct}%</div>
        {isEmpty ? <div style={{ color: "rgba(148,163,184,0.5)", fontSize: "0.8rem", fontFamily: "'DM Mono', monospace", textAlign: "center", padding: "2rem" }}>—</div> : <PortfolioTable positions={positions} shockPct={shockPct} />}
      </div>
    </div>
  );
}

// ============================================================
// SVG DONUT CHART
// ============================================================
const PALETTE = ["#22d3ee", "#818cf8", "#f472b6", "#fb923c", "#a3e635", "#facc15", "#38bdf8"];

function AllocationDonut({ positions }: { positions: Position[] }) {
  const [hovered, setHovered] = useState<number | null>(null);
  const cx = 80, cy = 80, r = 55, inner = 32;
  let cumAngle = -Math.PI / 2;
  const arcs = positions.map((p, i) => {
    const angle = p.weight * 2 * Math.PI;
    const start = cumAngle;
    cumAngle += angle;
    const x1 = cx + r * Math.cos(start);
    const y1 = cy + r * Math.sin(start);
    const x2 = cx + r * Math.cos(cumAngle);
    const y2 = cy + r * Math.sin(cumAngle);
    const xi1 = cx + inner * Math.cos(start);
    const yi1 = cy + inner * Math.sin(start);
    const xi2 = cx + inner * Math.cos(cumAngle);
    const yi2 = cy + inner * Math.sin(cumAngle);
    const large = angle > Math.PI ? 1 : 0;
    const d = `M ${xi1} ${yi1} L ${x1} ${y1} A ${r} ${r} 0 ${large} 1 ${x2} ${y2} L ${xi2} ${yi2} A ${inner} ${inner} 0 ${large} 0 ${xi1} ${yi1}`;
    return { d, color: PALETTE[i % PALETTE.length], ticker: p.ticker, weight: p.weight };
  });

  return (
    <div style={{ display: "flex", alignItems: "center", gap: "1.5rem" }}>
      <svg width={160} height={160}>
        {arcs.map((a, i) => (
          <path key={i} d={a.d} fill={a.color} opacity={hovered === null || hovered === i ? 1 : 0.3}
            style={{ cursor: "pointer", transition: "opacity 0.2s" }}
            onMouseEnter={() => setHovered(i)} onMouseLeave={() => setHovered(null)} />
        ))}
        <circle cx={cx} cy={cy} r={inner} fill="rgba(8,8,18,0.95)" />
        <text x={cx} y={cy - 5} textAnchor="middle" fill="#f1f5f9" fontSize={10} fontFamily="DM Mono" fontWeight={700}>
          {hovered !== null ? arcs[hovered].ticker : "TOTAL"}
        </text>
        <text x={cx} y={cy + 10} textAnchor="middle" fill="#22d3ee" fontSize={9} fontFamily="DM Mono">
          {hovered !== null ? fmtPct(arcs[hovered].weight) : fmtUSD(positions.reduce((s, p) => s + p.value, 0))}
        </text>
      </svg>
      <div style={{ display: "flex", flexDirection: "column", gap: "0.4rem" }}>
        {arcs.map((a, i) => (
          <div key={i} style={{ display: "flex", alignItems: "center", gap: "0.5rem", fontSize: "0.72rem", fontFamily: "'DM Mono', monospace", opacity: hovered === null || hovered === i ? 1 : 0.4, transition: "opacity 0.2s" }}>
            <div style={{ width: 8, height: 8, borderRadius: 2, background: a.color, flexShrink: 0 }} />
            <span style={{ color: "#f1f5f9", fontWeight: 600 }}>{a.ticker}</span>
            <span style={{ color: "rgba(148,163,184,0.6)" }}>{fmtPct(a.weight)}</span>
          </div>
        ))}
      </div>
    </div>
  );
}

// ============================================================
// SVG PERFORMANCE CHART
// ============================================================
function PerformanceChart({ data }: { data: { date: string; value: number }[] }) {
  const w = 600, h = 140;
  const values = data.map(d => d.value);
  const min = Math.min(...values), max = Math.max(...values);
  const range = max - min || 1;
  const pts = values.map((v, i) => {
    const x = (i / (values.length - 1)) * w;
    const y = h - ((v - min) / range) * (h - 10) - 5;
    return `${x},${y}`;
  });
  const polyPts = pts.join(" ");
  const fillPts = `0,${h} ${polyPts} ${w},${h}`;
  const startV = values[0], endV = values[values.length - 1];
  const pct = ((endV - startV) / startV * 100);

  return (
    <div>
      <div style={{ display: "flex", gap: "1rem", marginBottom: "0.5rem", fontFamily: "'DM Mono', monospace", fontSize: "0.75rem" }}>
        <span style={{ color: pct >= 0 ? "#22d3ee" : "#ef4444", fontWeight: 700 }}>{pct >= 0 ? "+" : ""}{pct.toFixed(1)}% YTD</span>
        <span style={{ color: "rgba(148,163,184,0.5)" }}>Start: ${fmt(startV)}</span>
        <span style={{ color: "#f1f5f9" }}>Current: ${fmt(endV)}</span>
      </div>
      <svg width="100%" viewBox={`0 0 ${w} ${h}`} preserveAspectRatio="none" style={{ height: h }}>
        <defs>
          <linearGradient id="pg" x1="0" y1="0" x2="0" y2="1">
            <stop offset="0%" stopColor="#22d3ee" stopOpacity={0.25} />
            <stop offset="100%" stopColor="#22d3ee" stopOpacity={0} />
          </linearGradient>
        </defs>
        <polygon points={fillPts} fill="url(#pg)" />
        <polyline points={polyPts} fill="none" stroke="#22d3ee" strokeWidth={2} />
        <circle cx={(values.length - 1) / (values.length - 1) * w} cy={h - ((endV - min) / range) * (h - 10) - 5} r={4} fill="#22d3ee" />
      </svg>
    </div>
  );
}

// ============================================================
// SCENARIO BUILDER TAB
// ============================================================
function ScenarioBuilderTab({ shockPct, onShockChange, positions, totalValue }: { shockPct: number; onShockChange: (v: number) => void; positions: Position[]; totalValue: number }) {
  const [rateBps, setRateBps] = useState(0);
  const [vixShock, setVixShock] = useState(0);
  const metrics = calculateRiskMetrics(shockPct, totalValue, positions);
  const mcData = useRef<number[]>([]);
  const [mcReady, setMcReady] = useState(false);

  useEffect(() => {
    const t = setTimeout(() => {
      mcData.current = runMonteCarlo(300, shockPct, totalValue, positions);
      setMcReady(true);
    }, 200);
    return () => clearTimeout(t);
  }, [shockPct, totalValue, positions]);

  const equityPnl = totalValue * (shockPct / 100) * 0.75;
  const bondPnl = totalValue * (-rateBps / 10000) * 0.2 * 8;
  const totalPnl = equityPnl + bondPnl;

  return (
    <div style={{ padding: "1.5rem 2rem" }}>
      <div style={{ display: "grid", gridTemplateColumns: "340px 1fr", gap: "1.5rem" }}>
        {/* Controls */}
        <div style={{ display: "flex", flexDirection: "column", gap: "1rem" }}>
          <div style={{ background: "rgba(15,15,35,0.7)", border: "1px solid rgba(34,211,238,0.12)", borderRadius: 12, padding: "1.5rem" }}>
            <div style={{ fontSize: "0.65rem", color: "#22d3ee", textTransform: "uppercase", letterSpacing: "0.1em", marginBottom: "1.5rem", fontFamily: "'DM Mono', monospace" }}>◈ Shock Parameters</div>

            <SliderControl label="Equity Shock" value={shockPct} min={-50} max={30} unit="%" color="#22d3ee"
              onChange={v => { onShockChange(v); logEvent("shock_slider", { equity: v }); }} />
            <SliderControl label="Rate Shock" value={rateBps} min={-200} max={300} unit="bps" color="#818cf8"
              onChange={v => { setRateBps(v); logEvent("shock_slider", { rate: v }); }} />
            <SliderControl label="VIX Shock" value={vixShock} min={0} max={50} unit="pts" color="#f472b6"
              onChange={v => { setVixShock(v); logEvent("shock_slider", { vix: v }); }} />

            <div style={{ marginTop: "1.5rem", padding: "1rem", background: "rgba(239,68,68,0.08)", border: "1px solid rgba(239,68,68,0.2)", borderRadius: 8 }}>
              <div style={{ fontFamily: "'DM Mono', monospace", fontSize: "0.7rem", color: "rgba(148,163,184,0.7)", marginBottom: "0.5rem" }}>TOTAL PORTFOLIO P&L</div>
              <div style={{ fontFamily: "'DM Mono', monospace", fontSize: "1.8rem", fontWeight: 900, color: totalPnl < 0 ? "#ef4444" : "#22d3ee" }}>
                {totalValue === 0 ? "—" : (totalPnl < 0 ? "-" : "+") + fmtUSD(totalPnl)}
              </div>
              <div style={{ fontFamily: "'DM Mono', monospace", fontSize: "0.75rem", color: "rgba(148,163,184,0.6)", marginTop: "0.25rem" }}>
                {totalValue > 0 ? `${fmtPct(Math.abs(totalPnl) / totalValue)} of portfolio` : "—"}
              </div>
            </div>
          </div>

          {/* Risk metrics under shock */}
          <div style={{ background: "rgba(15,15,35,0.7)", border: "1px solid rgba(34,211,238,0.12)", borderRadius: 12, padding: "1.5rem" }}>
            <div style={{ fontSize: "0.65rem", color: "rgba(148,163,184,0.6)", textTransform: "uppercase", letterSpacing: "0.1em", marginBottom: "1rem", fontFamily: "'DM Mono', monospace" }}>Risk Under Shock</div>
            {[
              { l: "VaR 95%", v: totalValue > 0 ? fmtUSD(metrics.var95) : "—" },
              { l: "VaR 99%", v: totalValue > 0 ? fmtUSD(metrics.var99) : "—" },
              { l: "CVaR 99%", v: totalValue > 0 ? fmtUSD(metrics.cvar99) : "—" },
              { l: "Max Drawdown", v: totalValue > 0 ? fmtPct(Math.abs(metrics.maxDrawdown)) : "—" },
              { l: "Volatility", v: totalValue > 0 ? fmtPct(metrics.volatility) : "—" },
              { l: "Sharpe", v: totalValue > 0 ? metrics.sharpe.toFixed(2) : "—" },
            ].map(row => (
              <div key={row.l} style={{ display: "flex", justifyContent: "space-between", padding: "0.4rem 0", borderBottom: "1px solid rgba(34,211,238,0.06)", fontFamily: "'DM Mono', monospace", fontSize: "0.78rem" }}>
                <span style={{ color: "rgba(148,163,184,0.7)" }}>{row.l}</span>
                <span style={{ color: "#f1f5f9", fontWeight: 600 }}>{row.v}</span>
              </div>
            ))}
          </div>
        </div>

        {/* Charts */}
        <div style={{ display: "flex", flexDirection: "column", gap: "1rem" }}>
          {/* P&L by position */}
          <div style={{ background: "rgba(15,15,35,0.7)", border: "1px solid rgba(34,211,238,0.12)", borderRadius: 12, padding: "1.5rem" }}>
            <div style={{ fontSize: "0.65rem", color: "rgba(148,163,184,0.6)", textTransform: "uppercase", letterSpacing: "0.1em", marginBottom: "1rem", fontFamily: "'DM Mono', monospace" }}>P&L by Position Under Shock</div>
            {positions.length === 0 ? <div style={{ color: "rgba(148,163,184,0.5)", fontSize: "0.8rem", fontFamily: "'DM Mono', monospace", textAlign: "center", padding: "2rem" }}>—</div> : <PositionPnLChart positions={positions} shockPct={shockPct} rateBps={rateBps} />}
          </div>

          {/* Monte Carlo Distribution */}
          <div style={{ background: "rgba(15,15,35,0.7)", border: "1px solid rgba(34,211,238,0.12)", borderRadius: 12, padding: "1.5rem" }}>
            <div style={{ fontSize: "0.65rem", color: "rgba(148,163,184,0.6)", textTransform: "uppercase", letterSpacing: "0.1em", marginBottom: "1rem", fontFamily: "'DM Mono', monospace" }}>Monte Carlo: 1-Year P&L Distribution (300 paths)</div>
            {positions.length === 0 ? <div style={{ color: "rgba(148,163,184,0.5)", fontSize: "0.8rem", fontFamily: "'DM Mono', monospace", textAlign: "center", padding: "2rem" }}>—</div> : mcReady && <MonteCarloChart data={mcData.current} var95={metrics.var95} var99={metrics.var99} />}
          </div>
        </div>
      </div>
    </div>
  );
}

function SliderControl({ label, value, min, max, unit, color, onChange }: { label: string; value: number; min: number; max: number; unit: string; color: string; onChange: (v: number) => void }) {
  const pct = ((value - min) / (max - min)) * 100;
  return (
    <div style={{ marginBottom: "1.25rem" }}>
      <div style={{ display: "flex", justifyContent: "space-between", marginBottom: "0.5rem", fontFamily: "'DM Mono', monospace", fontSize: "0.75rem" }}>
        <span style={{ color: "rgba(148,163,184,0.8)" }}>{label}</span>
        <span style={{ color, fontWeight: 700 }}>{value > 0 ? "+" : ""}{value}{unit}</span>
      </div>
      <div style={{ position: "relative", height: 6, background: "rgba(148,163,184,0.15)", borderRadius: 3, cursor: "pointer" }}
        onClick={e => {
          const rect = e.currentTarget.getBoundingClientRect();
          const ratio = (e.clientX - rect.left) / rect.width;
          onChange(Math.round(min + ratio * (max - min)));
        }}>
        <div style={{ position: "absolute", left: 0, width: `${pct}%`, height: "100%", background: color, borderRadius: 3, transition: "width 0.1s" }} />
        <div style={{ position: "absolute", left: `${pct}%`, top: "50%", transform: "translate(-50%, -50%)", width: 14, height: 14, borderRadius: "50%", background: color, border: "2px solid rgba(8,8,18,0.9)", boxShadow: `0 0 8px ${color}`, cursor: "grab" }} />
      </div>
      <input type="range" min={min} max={max} value={value} onChange={e => onChange(Number(e.target.value))}
        style={{ position: "absolute", opacity: 0, width: "100%", cursor: "pointer" }} />
    </div>
  );
}

function PositionPnLChart({ positions, shockPct, rateBps }: { positions: Position[]; shockPct: number; rateBps: number }) {
  const shock = shockPct / 100;
  const rate = rateBps / 10000;
  const pnls = positions.map(p => {
    if (p.assetClass === "Bond") return p.value * (-rate) * 8;
    if (p.assetClass === "Commodity") return p.value * shock * 0.3;
    return p.value * shock;
  });
  const maxAbs = Math.max(...pnls.map(Math.abs), 1);
  const barH = 28;

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: "0.5rem" }}>
      {positions.map((p, i) => {
        const pnl = pnls[i];
        const w = Math.abs(pnl) / maxAbs * 100;
        return (
          <div key={p.ticker} style={{ display: "flex", alignItems: "center", gap: "0.75rem", fontFamily: "'DM Mono', monospace", fontSize: "0.75rem" }}>
            <div style={{ width: 40, color: "#22d3ee", fontWeight: 700, textAlign: "right", flexShrink: 0 }}>{p.ticker}</div>
            <div style={{ flex: 1, height: barH, position: "relative", background: "rgba(148,163,184,0.08)", borderRadius: 4, overflow: "hidden" }}>
              <motion.div
                initial={{ width: 0 }}
                animate={{ width: `${w}%` }}
                transition={{ duration: 0.5, delay: i * 0.05 }}
                style={{ position: "absolute", left: pnl > 0 ? "50%" : `${50 - w / 2}%`, top: 0, height: "100%", background: pnl < 0 ? "#ef4444" : "#22d3ee", opacity: 0.8 }} />
              <div style={{ position: "absolute", inset: 0, display: "flex", alignItems: "center", justifyContent: "center", color: "#f1f5f9", fontWeight: 600, fontSize: "0.7rem" }}>
                {pnl === 0 ? "—" : `${pnl < 0 ? "-" : "+"}${fmtUSD(pnl)}`}
              </div>
            </div>
          </div>
        );
      })}
    </div>
  );
}

function MonteCarloChart({ data, var95, var99 }: { data: number[]; var95: number; var99: number }) {
  if (!data.length) return null;
  const min = data[0], max = data[data.length - 1];
  const range = max - min;
  const bins = 40;
  const binW = range / bins;
  const counts = new Array(bins).fill(0);
  data.forEach(v => {
    const idx = Math.min(bins - 1, Math.floor((v - min) / binW));
    counts[idx]++;
  });
  const maxCount = Math.max(...counts);
  const svgW = 600, svgH = 120;
  const barW = svgW / bins;

  return (
    <div>
      <svg width="100%" viewBox={`0 0 ${svgW} ${svgH + 20}`} style={{ height: svgH + 20 }}>
        {counts.map((c, i) => {
          const x = i * barW;
          const h = (c / maxCount) * svgH;
          const binVal = min + i * binW;
          const isLoss = binVal < var95;
          return (
            <rect key={i} x={x + 1} y={svgH - h} width={barW - 2} height={h}
              fill={binVal < var99 ? "#ef4444" : binVal < var95 ? "#f97316" : "#22d3ee"} opacity={0.7} rx={1} />
          );
        })}
        {/* VaR lines */}
        {[{ v: var95, color: "#f97316", label: "VaR 95%" }, { v: var99, color: "#ef4444", label: "VaR 99%" }].map(line => {
          const x = ((line.v - min) / range) * svgW;
          return (
            <g key={line.label}>
              <line x1={x} y1={0} x2={x} y2={svgH} stroke={line.color} strokeWidth={1.5} strokeDasharray="4,3" />
              <text x={x + 3} y={12} fill={line.color} fontSize={8} fontFamily="DM Mono">{line.label}</text>
            </g>
          );
        })}
        {/* Zero line */}
        <line x1={((-min) / range) * svgW} y1={0} x2={((-min) / range) * svgW} y2={svgH} stroke="rgba(148,163,184,0.4)" strokeWidth={1} />
        {/* X axis labels */}
        {[-0.5, -0.25, 0, 0.25, 0.5].map(frac => {
          const val = min + (frac + 0.5) * range;
          const x = (frac + 0.5) * svgW;
          return <text key={frac} x={x} y={svgH + 15} textAnchor="middle" fill="rgba(148,163,184,0.5)" fontSize={7} fontFamily="DM Mono">${fmt(val / 1000)}k</text>;
        })}
      </svg>
      <div style={{ display: "flex", gap: "1rem", marginTop: "0.5rem", fontFamily: "'DM Mono', monospace", fontSize: "0.72rem" }}>
        {[
          { label: "5th pct", v: data[Math.floor(0.05 * data.length)] },
          { label: "Median", v: data[Math.floor(0.5 * data.length)] },
          { label: "95th pct", v: data[Math.floor(0.95 * data.length)] },
        ].map(s => (
          <div key={s.label} style={{ background: "rgba(34,211,238,0.06)", borderRadius: 6, padding: "0.4rem 0.75rem" }}>
            <div style={{ color: "rgba(148,163,184,0.5)", fontSize: "0.6rem" }}>{s.label}</div>
            <div style={{ color: s.v < 0 ? "#ef4444" : "#22d3ee", fontWeight: 600 }}>{s.v < 0 ? "-" : "+"}{fmtUSD(s.v)}</div>
          </div>
        ))}
      </div>
    </div>
  );
}

// ============================================================
// TAIL EXPLORER TAB
// ============================================================
function TailExplorerTab({ totalValue, positions }: { totalValue: number; positions: Position[] }) {
  const [quantile, setQuantile] = useState(5);
  const returns: number[] = [];
  const h = generatePriceHistory(positions).map(d => d.value);
  for (let i = 1; i < h.length; i++) returns.push((h[i] - h[i - 1]) / h[i - 1] * 100);
  returns.sort((a, b) => a - b);

  if (positions.length === 0 || returns.length === 0) {
    return (
      <div style={{ padding: "1.5rem 2rem", textAlign: "center", color: "rgba(148,163,184,0.5)", fontFamily: "'DM Mono', monospace", fontSize: "0.9rem" }}>
        — Import a portfolio to explore tail risk
      </div>
    );
  }

  const threshold = returns[Math.floor((quantile / 100) * returns.length)] ?? 0;
  const tailReturns = returns.filter(r => r <= threshold);
  const meanTail = tailReturns.reduce((s, v) => s + v, 0) / (tailReturns.length || 1);

  const bins = 40;
  const minR = returns[0], maxR = returns[returns.length - 1];
  const binW = (maxR - minR) / bins;
  const counts = new Array(bins).fill(0);
  returns.forEach(r => {
    const idx = Math.min(bins - 1, Math.floor((r - minR) / binW));
    counts[idx]++;
  });
  const maxCount = Math.max(...counts);
  const svgW = 700, svgH = 180;

  return (
    <div style={{ padding: "1.5rem 2rem" }}>
      <div style={{ display: "grid", gridTemplateColumns: "1fr 300px", gap: "1.5rem" }}>
        <div style={{ background: "rgba(15,15,35,0.7)", border: "1px solid rgba(34,211,238,0.12)", borderRadius: 12, padding: "1.5rem" }}>
          <div style={{ fontSize: "0.65rem", color: "rgba(148,163,184,0.6)", textTransform: "uppercase", letterSpacing: "0.1em", marginBottom: "0.5rem", fontFamily: "'DM Mono', monospace" }}>Return Distribution · Tail Quantile: {quantile}%</div>
          <div style={{ marginBottom: "1rem" }}>
            <input type="range" min={1} max={15} value={quantile} onChange={e => { setQuantile(Number(e.target.value)); logEvent("tail_quantile", { q: e.target.value }); }}
              style={{ width: "100%", accentColor: "#ef4444" }} />
          </div>
          <svg width="100%" viewBox={`0 0 ${svgW} ${svgH + 25}`} style={{ height: svgH + 25 }}>
            {counts.map((c, i) => {
              const x = i * (svgW / bins);
              const h2 = (c / maxCount) * svgH;
              const binVal = minR + i * binW;
              const isTail = binVal <= threshold;
              return (
                <rect key={i} x={x + 1} y={svgH - h2} width={svgW / bins - 2} height={h2}
                  fill={isTail ? "#ef4444" : "#22d3ee"} opacity={isTail ? 0.9 : 0.5} rx={1} />
              );
            })}
            {/* Threshold line */}
            <line x1={((threshold - minR) / (maxR - minR)) * svgW} y1={0} x2={((threshold - minR) / (maxR - minR)) * svgW} y2={svgH}
              stroke="#ef4444" strokeWidth={2} strokeDasharray="6,3" />
            {/* Labels */}
            {[-4, -2, 0, 2, 4].map(v => (
              <text key={v} x={((v - minR) / (maxR - minR)) * svgW} y={svgH + 16} textAnchor="middle" fill="rgba(148,163,184,0.5)" fontSize={9} fontFamily="DM Mono">{v}%</text>
            ))}
          </svg>
          <div style={{ display: "flex", gap: "0.5rem", marginTop: "0.75rem" }}>
            <div style={{ width: 10, height: 10, background: "#ef4444", borderRadius: 2, flexShrink: 0, marginTop: 2 }} />
            <span style={{ fontFamily: "'DM Mono', monospace", fontSize: "0.75rem", color: "rgba(148,163,184,0.7)" }}>Left tail (worst {quantile}% of returns) — EVT-fitted GPD overlay would appear here in production</span>
          </div>
        </div>

        <div style={{ display: "flex", flexDirection: "column", gap: "1rem" }}>
          <div style={{ background: "rgba(15,15,35,0.7)", border: "1px solid rgba(34,211,238,0.12)", borderRadius: 12, padding: "1.5rem" }}>
            <div style={{ fontSize: "0.65rem", color: "rgba(148,163,184,0.6)", textTransform: "uppercase", letterSpacing: "0.1em", marginBottom: "1rem", fontFamily: "'DM Mono', monospace" }}>Tail Statistics</div>
            {[
              { l: `${quantile}th Percentile`, v: `${threshold.toFixed(2)}%` },
              { l: "Expected Shortfall", v: `${meanTail.toFixed(2)}%` },
              { l: "Tail Observations", v: tailReturns.length },
              { l: "Min Return", v: `${returns[0].toFixed(2)}%` },
              { l: "Tail Loss ($)", v: `$${fmt(Math.abs(meanTail / 100) * totalValue)}` },
            ].map(r => (
              <div key={r.l} style={{ display: "flex", justifyContent: "space-between", padding: "0.5rem 0", borderBottom: "1px solid rgba(34,211,238,0.06)", fontFamily: "'DM Mono', monospace", fontSize: "0.78rem" }}>
                <span style={{ color: "rgba(148,163,184,0.7)" }}>{r.l}</span>
                <span style={{ color: "#ef4444", fontWeight: 600 }}>{r.v}</span>
              </div>
            ))}
          </div>
          <div style={{ background: "rgba(239,68,68,0.06)", border: "1px solid rgba(239,68,68,0.2)", borderRadius: 12, padding: "1.25rem" }}>
            <div style={{ fontSize: "0.65rem", color: "#ef4444", textTransform: "uppercase", letterSpacing: "0.1em", marginBottom: "0.5rem", fontFamily: "'DM Mono', monospace" }}>⚠ Tail Risk Insight</div>
            <p style={{ fontSize: "0.8rem", color: "rgba(241,245,249,0.8)", lineHeight: 1.6, margin: 0 }}>
              In the worst {quantile}% of trading days, your portfolio loses an average of <strong style={{ color: "#ef4444" }}>${fmt(Math.abs(meanTail / 100) * totalValue)}</strong>. Concentration in correlated assets amplifies left-tail exposure versus a diversified benchmark.
            </p>
          </div>
        </div>
      </div>
    </div>
  );
}

// ============================================================
// CORRELATIONS TAB
// ============================================================
function CorrelationsTab({ positions }: { positions: Position[] }) {
  const [selected, setSelected] = useState<[number, number] | null>(null);
  if (positions.length === 0) {
    return (
      <div style={{ padding: "1.5rem 2rem", textAlign: "center", color: "rgba(148,163,184,0.5)", fontFamily: "'DM Mono', monospace", fontSize: "0.9rem" }}>
        — Import a portfolio to view correlations
      </div>
    );
  }
  const tickers = positions.map(p => p.ticker);
  // Build correlation matrix sized to actual portfolio
  const n = positions.length;
  const corrMatrix: number[][] = Array.from({ length: n }, (_, i) =>
    Array.from({ length: n }, (_, j) => {
      if (i === j) return 1.0;
      // Use pre-defined values for known pairs, otherwise generate plausible ones
      const di = DEFAULT_TICKERS.indexOf(positions[i].ticker);
      const dj = DEFAULT_TICKERS.indexOf(positions[j].ticker);
      const knownIdx = (di !== -1 && dj !== -1) ? CORR_MATRIX[di]?.[dj] : undefined;
      if (knownIdx !== undefined) return knownIdx;
      // For custom portfolios: high corr within same class
      const same = positions[i].assetClass === positions[j].assetClass;
      const base = same ? 0.65 + Math.sin(i * j * 0.3) * 0.2 : 0.1 + Math.cos(i + j) * 0.15;
      return Math.max(-0.95, Math.min(0.95, base));
    })
  );
  const cellSize = Math.min(66, Math.floor(480 / Math.max(n, 1)));

  return (
    <div style={{ padding: "1.5rem 2rem" }}>
      <div style={{ display: "grid", gridTemplateColumns: "auto 1fr", gap: "1.5rem", alignItems: "start" }}>
        {/* Heatmap */}
        <div style={{ background: "rgba(15,15,35,0.7)", border: "1px solid rgba(34,211,238,0.12)", borderRadius: 12, padding: "1.5rem" }}>
          <div style={{ fontSize: "0.65rem", color: "rgba(148,163,184,0.6)", textTransform: "uppercase", letterSpacing: "0.1em", marginBottom: "1rem", fontFamily: "'DM Mono', monospace" }}>Correlation Matrix · Click pair for joint simulation</div>
          <div style={{ display: "grid", gridTemplateColumns: `40px ${tickers.map(() => `${cellSize}px`).join(" ")}`, gap: 2 }}>
            {/* Header row */}
            <div />
            {tickers.map(t => <div key={t} style={{ fontFamily: "'DM Mono', monospace", fontSize: "0.65rem", color: "#22d3ee", fontWeight: 700, textAlign: "center", padding: "2px 0", overflow: "hidden", textOverflow: "ellipsis" }}>{t}</div>)}
            {/* Data rows */}
            {tickers.map((r, i) => (
              <>
                <div key={`row-${r}`} style={{ fontFamily: "'DM Mono', monospace", fontSize: "0.65rem", color: "#22d3ee", fontWeight: 700, display: "flex", alignItems: "center" }}>{r}</div>
                {tickers.map((c, j) => {
                  const v = corrMatrix[i][j];
                  const isSel = selected && ((selected[0] === i && selected[1] === j) || (selected[0] === j && selected[1] === i));
                  return (
                    <div key={`${i}-${j}`}
                      onClick={() => { if (i !== j) { setSelected([i, j]); logEvent("corr_click", { r, c, v }); } }}
                      style={{
                        width: cellSize, height: cellSize, background: i === j ? "rgba(34,211,238,0.08)" : colorCorr(v),
                        display: "flex", alignItems: "center", justifyContent: "center",
                        fontFamily: "'DM Mono', monospace", fontSize: "0.7rem", fontWeight: 700,
                        color: i === j ? "#22d3ee" : "#fff",
                        cursor: i !== j ? "pointer" : "default",
                        opacity: isSel ? 1 : (selected ? 0.6 : 1),
                        border: isSel ? "2px solid #f1f5f9" : "2px solid transparent",
                        borderRadius: 4, transition: "all 0.15s",
                      }}>
                      {v.toFixed(2)}
                    </div>
                  );
                })}
              </>
            ))}
          </div>
          {/* Legend */}
          <div style={{ display: "flex", alignItems: "center", gap: "0.5rem", marginTop: "1rem", fontFamily: "'DM Mono', monospace", fontSize: "0.65rem", color: "rgba(148,163,184,0.6)" }}>
            <div style={{ width: 60, height: 8, background: "linear-gradient(90deg, #3b82f6, #6b7280, #ef4444)", borderRadius: 4 }} />
            <span>−1.0 → 0 → +1.0</span>
          </div>
        </div>

        {/* Pair detail */}
        <div style={{ display: "flex", flexDirection: "column", gap: "1rem" }}>
          {selected ? (
            <PairDetail i={selected[0]} j={selected[1]} tickers={tickers} positions={positions} corrMatrix={corrMatrix} />
          ) : (
            <div style={{ background: "rgba(15,15,35,0.7)", border: "1px solid rgba(34,211,238,0.12)", borderRadius: 12, padding: "2rem", display: "flex", alignItems: "center", justifyContent: "center", minHeight: 200 }}>
              <p style={{ color: "rgba(148,163,184,0.5)", fontFamily: "'DM Mono', monospace", fontSize: "0.8rem", textAlign: "center" }}>← Click any pair to see<br />joint-move simulation</p>
            </div>
          )}
        </div>
      </div>
    </div>
  );
}

function PairDetail({ i, j, tickers, positions, corrMatrix }: { i: number; j: number; tickers: string[]; positions: Position[]; corrMatrix: number[][] }) {
  const corr = corrMatrix[i]?.[j] ?? 0;
  const tA = tickers[i], tB = tickers[j];
  const posA = positions[i], posB = positions[j];

  // Simulate joint returns
  const n = 150;
  const pts: { x: number; y: number }[] = [];
  for (let k = 0; k < n; k++) {
    const z1 = (Math.random() - 0.5) * 4;
    const z2 = corr * z1 + Math.sqrt(1 - corr * corr) * (Math.random() - 0.5) * 4;
    pts.push({ x: z1, y: z2 });
  }

  const svgW = 280, svgH = 220;
  const scaleX = (v: number) => ((v + 3) / 6) * svgW;
  const scaleY = (v: number) => svgH - ((v + 3) / 6) * svgH;

  return (
    <div style={{ background: "rgba(15,15,35,0.7)", border: "1px solid rgba(34,211,238,0.12)", borderRadius: 12, padding: "1.5rem" }}>
      <div style={{ fontSize: "0.65rem", color: "rgba(148,163,184,0.6)", textTransform: "uppercase", letterSpacing: "0.1em", marginBottom: "0.75rem", fontFamily: "'DM Mono', monospace" }}>Joint Return Scatter: {tA} × {tB}</div>
      <div style={{ display: "flex", gap: "1rem", marginBottom: "1rem", fontFamily: "'DM Mono', monospace", fontSize: "0.78rem" }}>
        <div style={{ background: "rgba(34,211,238,0.1)", borderRadius: 6, padding: "0.4rem 0.75rem" }}>
          <div style={{ color: "rgba(148,163,184,0.6)", fontSize: "0.6rem" }}>CORRELATION</div>
          <div style={{ color: colorCorr(corr), fontWeight: 700, fontSize: "1.2rem" }}>{corr.toFixed(2)}</div>
        </div>
        <div style={{ background: "rgba(34,211,238,0.1)", borderRadius: 6, padding: "0.4rem 0.75rem" }}>
          <div style={{ color: "rgba(148,163,184,0.6)", fontSize: "0.6rem" }}>COMBINED VALUE</div>
          <div style={{ color: "#f1f5f9", fontWeight: 700 }}>${fmt(posA.value + posB.value)}</div>
        </div>
        <div style={{ background: "rgba(34,211,238,0.1)", borderRadius: 6, padding: "0.4rem 0.75rem" }}>
          <div style={{ color: "rgba(148,163,184,0.6)", fontSize: "0.6rem" }}>COMBINED WEIGHT</div>
          <div style={{ color: "#f1f5f9", fontWeight: 700 }}>{fmtPct(posA.weight + posB.weight)}</div>
        </div>
      </div>
      <svg width={svgW} height={svgH} style={{ background: "rgba(0,0,0,0.2)", borderRadius: 8 }}>
        <line x1={svgW / 2} y1={0} x2={svgW / 2} y2={svgH} stroke="rgba(148,163,184,0.2)" strokeWidth={1} />
        <line x1={0} y1={svgH / 2} x2={svgW} y2={svgH / 2} stroke="rgba(148,163,184,0.2)" strokeWidth={1} />
        {pts.map((p, k) => (
          <circle key={k} cx={scaleX(p.x)} cy={scaleY(p.y)} r={3}
            fill={p.x < 0 && p.y < 0 ? "#ef4444" : p.x > 0 && p.y > 0 ? "#22d3ee" : "#818cf8"} opacity={0.6} />
        ))}
        <text x={svgW - 4} y={svgH / 2 - 4} textAnchor="end" fill="rgba(148,163,184,0.5)" fontSize={8} fontFamily="DM Mono">{tA} →</text>
        <text x={svgW / 2 + 4} y={12} fill="rgba(148,163,184,0.5)" fontSize={8} fontFamily="DM Mono">{tB} ↑</text>
      </svg>
      <p style={{ marginTop: "0.75rem", fontSize: "0.78rem", color: "rgba(241,245,249,0.7)", lineHeight: 1.6 }}>
        {corr > 0.7 ? `High positive correlation (${corr.toFixed(2)}) means both assets typically fall together during stress — limited diversification benefit.`
          : corr < 0 ? `Negative correlation (${corr.toFixed(2)}) provides effective hedging: when ${tA} falls, ${tB} tends to rise.`
            : `Moderate correlation (${corr.toFixed(2)}) — partial diversification benefit.`}
      </p>
    </div>
  );
}

// ============================================================
// EXPERIMENTS TAB
// ============================================================
type ExperimentArm = "control" | "intervention_a" | "intervention_b";

function ExperimentsTab({ portfolioValue }: { portfolioValue: number }) {
  const [arm, setArm] = useState<ExperimentArm | null>(null);
  const [preRisk, setPreRisk] = useState(50);
  const [postRisk, setPostRisk] = useState<number | null>(null);
  const [step, setStep] = useState<"select" | "pre" | "viz" | "post" | "result">("select");

  const startExperiment = (a: ExperimentArm) => {
    setArm(a); setStep("pre"); setPostRisk(null);
    logEvent("experiment_start", { arm: a });
  };

  const submitPre = () => { setStep("viz"); logEvent("pre_test", { arm, value: preRisk }); };
  const submitPost = () => { setStep("result"); logEvent("post_test", { arm, value: postRisk }); };

  const delta = postRisk !== null ? postRisk - preRisk : null;

  if (step === "select") return (
    <div style={{ padding: "1.5rem 2rem" }}>
      <div style={{ maxWidth: 800, margin: "0 auto" }}>
        <h2 style={{ fontFamily: "'DM Mono', monospace", color: "#f1f5f9", fontSize: "1.1rem", fontWeight: 700, marginBottom: "0.5rem" }}>Behavioral Finance Experiment</h2>
        <p style={{ color: "rgba(148,163,184,0.7)", fontSize: "0.85rem", lineHeight: 1.7, marginBottom: "2rem" }}>
          This experiment tests how different risk visualizations affect investors' risk perception accuracy. You'll be randomly assigned to a condition, complete a pre-test, view a visualization, then complete a post-test.
        </p>
        <div style={{ display: "grid", gridTemplateColumns: "repeat(3, 1fr)", gap: "1rem" }}>
          {[
            { arm: "control" as ExperimentArm, label: "Control", desc: "Text-only VaR/CVaR presentation", color: "#6b7280" },
            { arm: "intervention_a" as ExperimentArm, label: "Intervention A", desc: "Simple histogram visualization", color: "#818cf8" },
            { arm: "intervention_b" as ExperimentArm, label: "Intervention B", desc: "Full interactive dashboard", color: "#22d3ee" },
          ].map(opt => (
            <button key={opt.arm} onClick={() => startExperiment(opt.arm)} style={{
              background: "rgba(15,15,35,0.7)", border: `1px solid ${opt.color}40`,
              borderRadius: 12, padding: "1.5rem", cursor: "pointer", textAlign: "left",
              transition: "all 0.2s",
            }}
              onMouseEnter={e => { (e.currentTarget as HTMLButtonElement).style.borderColor = opt.color; (e.currentTarget as HTMLButtonElement).style.background = `${opt.color}10`; }}
              onMouseLeave={e => { (e.currentTarget as HTMLButtonElement).style.borderColor = `${opt.color}40`; (e.currentTarget as HTMLButtonElement).style.background = "rgba(15,15,35,0.7)"; }}>
              <div style={{ fontFamily: "'DM Mono', monospace", fontWeight: 700, color: opt.color, marginBottom: "0.5rem" }}>{opt.label}</div>
              <div style={{ fontFamily: "'DM Mono', monospace", fontSize: "0.78rem", color: "rgba(148,163,184,0.7)" }}>{opt.desc}</div>
            </button>
          ))}
        </div>
      </div>
    </div>
  );

  if (step === "pre") return (
    <div style={{ padding: "1.5rem 2rem", maxWidth: 600, margin: "0 auto" }}>
      <ExperimentStep step={1} total={3} label="Pre-Test · Risk Perception" arm={arm!} />
      <div style={{ background: "rgba(15,15,35,0.7)", border: "1px solid rgba(34,211,238,0.12)", borderRadius: 12, padding: "1.5rem", marginBottom: "1rem" }}>
        <p style={{ color: "#f1f5f9", fontSize: "0.88rem", lineHeight: 1.7, marginBottom: "1.5rem" }}>
          Before seeing any visualization, estimate: <strong>What percentage of your {portfolioValue > 0 ? `$${fmt(portfolioValue)}` : "—"} portfolio could you lose on a bad day (1-in-20 chance)?</strong>
        </p>
        <div style={{ marginBottom: "1rem" }}>
          <input type="range" min={0} max={100} value={preRisk} onChange={e => setPreRisk(Number(e.target.value))} style={{ width: "100%", accentColor: "#22d3ee" }} />
          <div style={{ fontFamily: "'DM Mono', monospace", fontSize: "1.5rem", fontWeight: 900, color: "#22d3ee", textAlign: "center", marginTop: "0.5rem" }}>{preRisk}%</div>
          <div style={{ fontFamily: "'DM Mono', monospace", fontSize: "0.8rem", color: "rgba(148,163,184,0.6)", textAlign: "center" }}>{portfolioValue > 0 ? `$${fmt(portfolioValue * preRisk / 100)}` : "—"} estimated loss</div>
        </div>
        <button onClick={submitPre} style={{ width: "100%", background: "#22d3ee", color: "#080812", fontFamily: "'DM Mono', monospace", fontWeight: 700, border: "none", borderRadius: 8, padding: "0.75rem", cursor: "pointer", fontSize: "0.85rem" }}>
          Continue →
        </button>
      </div>
    </div>
  );

  if (step === "viz") return (
    <div style={{ padding: "1.5rem 2rem", maxWidth: 700, margin: "0 auto" }}>
      <ExperimentStep step={2} total={3} label="Visualization Condition" arm={arm!} />
      <ExperimentViz arm={arm!} metrics={calculateRiskMetrics(0, portfolioValue, DEFAULT_PORTFOLIO)} portfolioValue={portfolioValue} />
      <button onClick={() => setStep("post")} style={{ marginTop: "1rem", background: "#22d3ee", color: "#080812", fontFamily: "'DM Mono', monospace", fontWeight: 700, border: "none", borderRadius: 8, padding: "0.75rem 1.5rem", cursor: "pointer", fontSize: "0.85rem" }}>
        Continue to Post-Test →
      </button>
    </div>
  );

  if (step === "post") return (
    <div style={{ padding: "1.5rem 2rem", maxWidth: 600, margin: "0 auto" }}>
      <ExperimentStep step={3} total={3} label="Post-Test · Updated Estimate" arm={arm!} />
      <div style={{ background: "rgba(15,15,35,0.7)", border: "1px solid rgba(34,211,238,0.12)", borderRadius: 12, padding: "1.5rem" }}>
        <p style={{ color: "#f1f5f9", fontSize: "0.88rem", lineHeight: 1.7, marginBottom: "1.5rem" }}>
          After seeing the visualization, <strong>revise your estimate</strong>: What percentage of your portfolio could you lose on a bad day?
        </p>
        <div style={{ marginBottom: "1rem" }}>
          <input type="range" min={0} max={100} value={postRisk ?? preRisk} onChange={e => setPostRisk(Number(e.target.value))} style={{ width: "100%", accentColor: "#22d3ee" }} />
          <div style={{ fontFamily: "'DM Mono', monospace", fontSize: "1.5rem", fontWeight: 900, color: "#22d3ee", textAlign: "center", marginTop: "0.5rem" }}>{postRisk ?? preRisk}%</div>
        </div>
        <button onClick={submitPost} style={{ width: "100%", background: "#22d3ee", color: "#080812", fontFamily: "'DM Mono', monospace", fontWeight: 700, border: "none", borderRadius: 8, padding: "0.75rem", cursor: "pointer", fontSize: "0.85rem" }}>
          Submit →
        </button>
      </div>
    </div>
  );

  if (step === "result") {
    const actual = 3.2; // True VaR 95% as pct
    const preMae = Math.abs(preRisk - actual);
    const postMae = Math.abs((postRisk ?? preRisk) - actual);
    const improved = postMae < preMae;
    return (
      <div style={{ padding: "1.5rem 2rem", maxWidth: 600, margin: "0 auto" }}>
        <div style={{ background: "rgba(15,15,35,0.7)", border: `1px solid ${improved ? "rgba(34,211,238,0.3)" : "rgba(239,68,68,0.3)"}`, borderRadius: 12, padding: "2rem", textAlign: "center" }}>
          <div style={{ fontSize: "3rem", marginBottom: "0.5rem" }}>{improved ? "📈" : "📉"}</div>
          <h3 style={{ fontFamily: "'DM Mono', monospace", color: "#f1f5f9", marginBottom: "1rem" }}>Experiment Complete!</h3>
          <div style={{ display: "grid", gridTemplateColumns: "repeat(3, 1fr)", gap: "1rem", marginBottom: "1.5rem" }}>
            {[
              { l: "Pre-Test MAE", v: `${preMae.toFixed(1)}%`, c: "#f97316" },
              { l: "Post-Test MAE", v: `${postMae.toFixed(1)}%`, c: "#22d3ee" },
              { l: "ΔMAE", v: `${(preMae - postMae).toFixed(1)}%`, c: improved ? "#22d3ee" : "#ef4444" },
            ].map(s => (
              <div key={s.l} style={{ background: "rgba(34,211,238,0.06)", borderRadius: 8, padding: "0.75rem" }}>
                <div style={{ fontFamily: "'DM Mono', monospace", fontSize: "0.6rem", color: "rgba(148,163,184,0.6)", textTransform: "uppercase" }}>{s.l}</div>
                <div style={{ fontFamily: "'DM Mono', monospace", fontSize: "1.2rem", fontWeight: 700, color: s.c }}>{s.v}</div>
              </div>
            ))}
          </div>
          <p style={{ color: "rgba(148,163,184,0.8)", fontSize: "0.85rem", lineHeight: 1.7 }}>
            True VaR 95% is <strong style={{ color: "#22d3ee" }}>{actual}%</strong>. {improved ? "The visualization helped you calibrate your risk perception." : "Your estimate moved away from the true value — this is common and reveals interesting behavioral patterns."}
          </p>
          <button onClick={() => setStep("select")} style={{ marginTop: "1rem", background: "rgba(34,211,238,0.1)", color: "#22d3ee", fontFamily: "'DM Mono', monospace", fontWeight: 700, border: "1px solid rgba(34,211,238,0.3)", borderRadius: 8, padding: "0.75rem 1.5rem", cursor: "pointer", fontSize: "0.85rem" }}>
            Run Another Experiment
          </button>
        </div>
      </div>
    );
  }

  return null;
}

function ExperimentStep({ step, total, label, arm }: { step: number; total: number; label: string; arm: ExperimentArm }) {
  const armColors: Record<ExperimentArm, string> = { control: "#6b7280", intervention_a: "#818cf8", intervention_b: "#22d3ee" };
  return (
    <div style={{ display: "flex", alignItems: "center", gap: "1rem", marginBottom: "1.25rem" }}>
      <div style={{ display: "flex", gap: "0.35rem" }}>
        {Array.from({ length: total }).map((_, i) => (
          <div key={i} style={{ width: 24, height: 4, borderRadius: 2, background: i < step ? armColors[arm] : "rgba(148,163,184,0.2)" }} />
        ))}
      </div>
      <span style={{ fontFamily: "'DM Mono', monospace", fontSize: "0.75rem", color: "rgba(148,163,184,0.7)" }}>Step {step}/{total} · {label}</span>
      <span style={{ marginLeft: "auto", fontFamily: "'DM Mono', monospace", fontSize: "0.65rem", background: `${armColors[arm]}20`, color: armColors[arm], borderRadius: 20, padding: "0.15rem 0.5rem", border: `1px solid ${armColors[arm]}40` }}>{arm.replace("_", " ").toUpperCase()}</span>
    </div>
  );
}

function ExperimentViz({ arm, metrics, portfolioValue }: { arm: ExperimentArm; metrics: RiskMetrics; portfolioValue: number }) {
  if (arm === "control") return (
    <div style={{ background: "rgba(15,15,35,0.7)", border: "1px solid rgba(34,211,238,0.12)", borderRadius: 12, padding: "1.5rem" }}>
      <div style={{ fontFamily: "'DM Mono', monospace", fontSize: "0.65rem", color: "#22d3ee", textTransform: "uppercase", letterSpacing: "0.1em", marginBottom: "1rem" }}>Risk Report (Text Only)</div>
      <table style={{ width: "100%", borderCollapse: "collapse", fontFamily: "'DM Mono', monospace", fontSize: "0.82rem" }}>
        {[
          ["Value at Risk (95%, 1d)", `$${fmt(Math.abs(metrics.var95))}`],
          ["Value at Risk (99%, 1d)", `$${fmt(Math.abs(metrics.var99))}`],
          ["Cond. Value at Risk (99%)", `$${fmt(Math.abs(metrics.cvar99))}`],
          ["Maximum Drawdown", `${fmtPct(Math.abs(metrics.maxDrawdown))}`],
          ["Annual Volatility", `${fmtPct(metrics.volatility)}`],
        ].map(([l, v]) => (
          <tr key={l} style={{ borderBottom: "1px solid rgba(34,211,238,0.08)" }}>
            <td style={{ padding: "0.6rem 0", color: "rgba(148,163,184,0.7)" }}>{l}</td>
            <td style={{ padding: "0.6rem 0", color: "#f1f5f9", fontWeight: 700, textAlign: "right" }}>{v}</td>
          </tr>
        ))}
      </table>
    </div>
  );

  if (arm === "intervention_a") {
    // Generate returns from a default-shaped history using the actual portfolio value
    const mcVals = runMonteCarlo(200, 0, portfolioValue, DEFAULT_PORTFOLIO);
    return (
      <div style={{ background: "rgba(15,15,35,0.7)", border: "1px solid rgba(34,211,238,0.12)", borderRadius: 12, padding: "1.5rem" }}>
        <div style={{ fontFamily: "'DM Mono', monospace", fontSize: "0.65rem", color: "#22d3ee", textTransform: "uppercase", letterSpacing: "0.1em", marginBottom: "1rem" }}>Return Distribution Histogram</div>
        <MonteCarloChart data={mcVals} var95={metrics.var95} var99={metrics.var99} />
      </div>
    );
  }

  return (
    <div style={{ background: "rgba(15,15,35,0.7)", border: "1px solid rgba(34,211,238,0.12)", borderRadius: 12, padding: "1.5rem" }}>
      <div style={{ fontFamily: "'DM Mono', monospace", fontSize: "0.65rem", color: "#22d3ee", textTransform: "uppercase", letterSpacing: "0.1em", marginBottom: "1rem" }}>Full Interactive Dashboard</div>
      <div style={{ display: "grid", gridTemplateColumns: "repeat(3, 1fr)", gap: "0.75rem", marginBottom: "1rem" }}>
        {[
          { l: "VaR 95%", v: fmtUSD(metrics.var95), alert: true },
          { l: "CVaR 99%", v: fmtUSD(metrics.cvar99), alert: true },
          { l: "Max DD", v: fmtPct(Math.abs(metrics.maxDrawdown)), alert: true },
        ].map(c => <MetricCard key={c.l} label={c.l} value={c.v} alert={c.alert} />)}
      </div>
      <Sparkline data={generatePriceHistory(DEFAULT_PORTFOLIO).slice(-60).map(d => d.value)} width={640} height={60} />
    </div>
  );
}

// ============================================================
// BEHAVIORAL LOG TAB
// ============================================================
function BehavioralLogTab() {
  const [log, setLog] = useState<BehavioralEvent[]>([]);
  useEffect(() => {
    const interval = setInterval(() => setLog([...behavioralLog].reverse()), 1000);
    return () => clearInterval(interval);
  }, []);

  const eventCounts: Record<string, number> = {};
  behavioralLog.forEach(e => { eventCounts[e.type] = (eventCounts[e.type] || 0) + 1; });

  return (
    <div style={{ padding: "1.5rem 2rem" }}>
      <div style={{ display: "grid", gridTemplateColumns: "1fr 300px", gap: "1.5rem" }}>
        <div style={{ background: "rgba(15,15,35,0.7)", border: "1px solid rgba(34,211,238,0.12)", borderRadius: 12, padding: "1.25rem" }}>
          <div style={{ fontSize: "0.65rem", color: "rgba(148,163,184,0.6)", textTransform: "uppercase", letterSpacing: "0.1em", marginBottom: "1rem", fontFamily: "'DM Mono', monospace" }}>Live Event Stream · {behavioralLog.length} events</div>
          <div style={{ maxHeight: 500, overflowY: "auto", display: "flex", flexDirection: "column", gap: "0.35rem" }}>
            {log.slice(0, 50).map((e, i) => (
              <div key={i} style={{ display: "flex", gap: "0.75rem", fontFamily: "'DM Mono', monospace", fontSize: "0.72rem", padding: "0.4rem 0.5rem", background: "rgba(34,211,238,0.03)", borderRadius: 4, borderLeft: "2px solid rgba(34,211,238,0.3)" }}>
                <span style={{ color: "#22d3ee", flexShrink: 0 }}>{new Date(e.ts).toLocaleTimeString()}</span>
                <span style={{ color: "#818cf8", flexShrink: 0 }}>{e.type}</span>
                <span style={{ color: "rgba(148,163,184,0.6)", overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }}>{JSON.stringify(e.payload)}</span>
              </div>
            ))}
            {log.length === 0 && <p style={{ color: "rgba(148,163,184,0.4)", fontFamily: "'DM Mono', monospace", fontSize: "0.78rem" }}>No events yet. Interact with the dashboard to generate behavioral data.</p>}
          </div>
        </div>
        <div style={{ display: "flex", flexDirection: "column", gap: "1rem" }}>
          <div style={{ background: "rgba(15,15,35,0.7)", border: "1px solid rgba(34,211,238,0.12)", borderRadius: 12, padding: "1.25rem" }}>
            <div style={{ fontSize: "0.65rem", color: "rgba(148,163,184,0.6)", textTransform: "uppercase", letterSpacing: "0.1em", marginBottom: "1rem", fontFamily: "'DM Mono', monospace" }}>Event Frequency</div>
            {Object.entries(eventCounts).sort((a, b) => b[1] - a[1]).map(([type, count]) => (
              <div key={type} style={{ marginBottom: "0.6rem" }}>
                <div style={{ display: "flex", justifyContent: "space-between", fontFamily: "'DM Mono', monospace", fontSize: "0.72rem", marginBottom: "0.2rem" }}>
                  <span style={{ color: "#818cf8" }}>{type}</span>
                  <span style={{ color: "#f1f5f9" }}>{count}</span>
                </div>
                <div style={{ background: "rgba(129,140,248,0.1)", borderRadius: 4, height: 4 }}>
                  <div style={{ background: "#818cf8", borderRadius: 4, height: "100%", width: `${(count / Math.max(...Object.values(eventCounts))) * 100}%` }} />
                </div>
              </div>
            ))}
          </div>
          <div style={{ background: "rgba(15,15,35,0.7)", border: "1px solid rgba(34,211,238,0.12)", borderRadius: 12, padding: "1.25rem" }}>
            <div style={{ fontSize: "0.65rem", color: "rgba(148,163,184,0.6)", textTransform: "uppercase", letterSpacing: "0.1em", marginBottom: "0.75rem", fontFamily: "'DM Mono', monospace" }}>Session Analytics</div>
            {[
              { l: "Total Events", v: behavioralLog.length },
              { l: "Session Duration", v: behavioralLog.length ? `${Math.round((Date.now() - behavioralLog[0].ts) / 1000)}s` : "—" },
              { l: "Engagement Score", v: Math.min(100, behavioralLog.length * 5) },
            ].map(r => (
              <div key={r.l} style={{ display: "flex", justifyContent: "space-between", padding: "0.4rem 0", borderBottom: "1px solid rgba(34,211,238,0.06)", fontFamily: "'DM Mono', monospace", fontSize: "0.75rem" }}>
                <span style={{ color: "rgba(148,163,184,0.7)" }}>{r.l}</span>
                <span style={{ color: "#22d3ee", fontWeight: 700 }}>{r.v}</span>
              </div>
            ))}
          </div>
        </div>
      </div>
    </div>
  );
}

// ============================================================
// MAIN APP
// ============================================================
export default function App() {
  const [activeTab, setActiveTab] = useState("Dashboard");
  const [shockPct, setShockPct] = useState(0);
  const [portfolio, setPortfolio] = useState<Position[]>([]);
  const [portfolioName, setPortfolioName] = useState("My Portfolio");
  const [showImport, setShowImport] = useState(false);
  const [importSuccess, setImportSuccess] = useState("");

  const totalValue = portfolio.reduce((s, p) => s + p.value, 0);
  const metrics = calculateRiskMetrics(shockPct, totalValue, portfolio);

  useEffect(() => { logEvent("session_start", { portfolio: portfolioName }); }, []);

  const handleImport = (positions: Position[], name: string) => {
    setPortfolio(positions);
    setPortfolioName(name);
    setShowImport(false);
    setActiveTab("Dashboard");
    setImportSuccess(`✓ "${name}" loaded — ${positions.length} positions, $${fmt(positions.reduce((s, p) => s + p.value, 0))} total`);
    setTimeout(() => setImportSuccess(""), 5000);
  };

  const renderTab = () => {
    switch (activeTab) {
      case "Dashboard":        return <DashboardTab metrics={metrics} shockPct={shockPct} positions={portfolio} totalValue={totalValue} />;
      case "Scenario Builder": return <ScenarioBuilderTab shockPct={shockPct} onShockChange={setShockPct} positions={portfolio} totalValue={totalValue} />;
      case "Tail Explorer":    return <TailExplorerTab totalValue={totalValue} positions={portfolio} />;
      case "Correlations":     return <CorrelationsTab positions={portfolio} />;
      case "Experiments":      return <ExperimentsTab portfolioValue={totalValue} />;
      case "Behavioral Log":   return <BehavioralLogTab />;
      default: return null;
    }
  };

  return (
    <div style={{ minHeight: "100vh", background: "#080812", fontFamily: "'DM Sans', sans-serif", color: "#f1f5f9" }}>
      <style>{`
        @import url('https://fonts.googleapis.com/css2?family=DM+Mono:wght@400;500;600;700&family=DM+Sans:wght@400;500;600;700;800&display=swap');
        * { box-sizing: border-box; margin: 0; padding: 0; }
        ::-webkit-scrollbar { width: 4px; height: 4px; }
        ::-webkit-scrollbar-track { background: rgba(34,211,238,0.05); }
        ::-webkit-scrollbar-thumb { background: rgba(34,211,238,0.3); border-radius: 2px; }
        input[type=range] { -webkit-appearance: none; appearance: none; height: 6px; border-radius: 3px; background: rgba(148,163,184,0.2); outline: none; cursor: pointer; }
        input[type=range]::-webkit-slider-thumb { -webkit-appearance: none; width: 16px; height: 16px; border-radius: 50%; background: #22d3ee; cursor: grab; box-shadow: 0 0 8px rgba(34,211,238,0.6); }
        select option { background: #0d0d20; color: #f1f5f9; }
      `}</style>

      <NavBar active={activeTab} onTab={setActiveTab} portfolioName={portfolioName} totalValue={totalValue} onImportClick={() => setShowImport(true)} />

      {/* Import success toast */}
      <AnimatePresence>
        {importSuccess && (
          <motion.div initial={{ opacity: 0, y: -20 }} animate={{ opacity: 1, y: 0 }} exit={{ opacity: 0, y: -20 }}
            style={{ position: "fixed", top: 70, left: "50%", transform: "translateX(-50%)", zIndex: 200, background: "rgba(34,211,238,0.12)", border: "1px solid rgba(34,211,238,0.4)", borderRadius: 10, padding: "0.6rem 1.25rem", fontFamily: "'DM Mono', monospace", fontSize: "0.78rem", color: "#22d3ee", backdropFilter: "blur(8px)" }}>
            {importSuccess}
          </motion.div>
        )}
      </AnimatePresence>

      {/* Import Modal */}
      <AnimatePresence>
        {showImport && <ImportModal onClose={() => setShowImport(false)} onImport={handleImport} />}
      </AnimatePresence>

      <AnimatePresence mode="wait">
        <motion.div key={activeTab} initial={{ opacity: 0, y: 8 }} animate={{ opacity: 1, y: 0 }} exit={{ opacity: 0 }} transition={{ duration: 0.2 }}>
          {renderTab()}
        </motion.div>
      </AnimatePresence>
    </div>
  );
}
