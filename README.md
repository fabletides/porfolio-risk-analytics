# RiskLens v2.0 — Portfolio Risk Analytics & Behavioral Finance Platform

> Research-grade portfolio risk analysis with behavioral finance experiments for retail investors ($10k–$250k AUM)

[![Python](https://img.shields.io/badge/Python-3.11-blue)](https://python.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115-green)](https://fastapi.tiangolo.com)
[![React](https://img.shields.io/badge/React-18.3-cyan)](https://react.dev)
[![TypeScript](https://img.shields.io/badge/TypeScript-5.5-blue)](https://typescriptlang.org)

---

## ✨ Features

### 📊 Risk Analytics Engine
- **Historical Simulation** — VaR/CVaR from actual return distribution
- **Monte Carlo** — 10,000 path simulation with bootstrap & parametric options
- **Extreme Value Theory (EVT)** — GPD Peak-Over-Threshold tail fitting
- **Copula Models** — Gaussian, t, Vine for nonlinear dependency modeling
- **DCC-GARCH** — Dynamic conditional correlations
- **PCA Factor Model** — Identify dominant portfolio risk factors
- **Risk Budgeting** — Marginal risk contribution per position

### 🧠 Behavioral Finance
- **Pre/Post Experiments** — Measure how visualizations affect risk perception
- **A/B/C Multi-Arm Tests** — Control vs Intervention A (histogram) vs Intervention B (full interactive)
- **Investor Persona Classification** — Overconfident | Loss-Averse | Conservative | Informed
- **Calibration Metrics** — ΔMAE, Cohen's d, calibration error, decision change rate
- **Uplift Modeling** — Causal inference for intervention effects

### 🎨 Interactive Dashboard
- **Scenario Builder** — Drag sliders for equity/rate/VIX shocks, animated P&L
- **Tail Explorer** — Return distribution with EVT overlay and quantile selection
- **Correlation Heatmap** — Click pairs for joint-move simulation
- **Portfolio Narrative** — Auto-generated risk story with position-level insights
- **Behavioral Log** — Live event stream with session analytics

---

## 🚀 Quick Start

### Option 1: No Docker (Recommended for Dev)

```bash
# Prerequisites: Python 3.10+, Node.js 18+
chmod +x start.sh
./start.sh
```

Open **http://localhost:3000**

### Option 2: Docker Compose (Full Stack)

```bash
docker-compose up --build
```

This starts:
- PostgreSQL + TimescaleDB on port 5432
- FastAPI backend on port 8000  
- React frontend on port 3000

### Option 3: Manual Setup

**Backend:**
```bash
cd backend
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
uvicorn main:app --reload --port 8000
```

**Frontend:**
```bash
cd frontend
npm install
npm run dev
```

---

## 📁 Project Structure

```
portfolio-risk-v2/
├── frontend/
│   ├── src/
│   │   ├── App.tsx              # Main React application
│   │   ├── components/          # UI components
│   │   └── index.css            # Global styles
│   ├── package.json
│   └── vite.config.ts
├── backend/
│   ├── main.py                  # FastAPI application
│   ├── risk/
│   │   ├── engine.py            # Risk calculations (VaR, MC, EVT, Copula, PCA)
│   │   └── behavioral.py        # Behavioral analytics engine
│   ├── db/
│   │   ├── database.py          # SQLite (dev) / PostgreSQL (prod) layer
│   │   └── schema.sql           # PostgreSQL + TimescaleDB production schema
│   ├── requirements.txt
│   └── Dockerfile
├── sample_data/
│   ├── demo_portfolio.csv       # 7-asset demo portfolio
│   └── conservative_portfolio.csv
├── docker-compose.yml
├── start.sh
└── README.md
```

---

## 🔌 API Reference

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/health` | GET | Health check |
| `/upload_portfolio` | POST | Upload & process portfolio |
| `/calculate_risk` | POST | Run full risk suite |
| `/get_visualization_data/{id}` | GET | Plotly-ready chart JSON |
| `/log_event` | POST | Behavioral event logging |
| `/prepost_test` | POST | Pre/post survey response |
| `/experiment/{id}/results` | GET | A/B test statistics |
| `/export_report/{id}` | GET | CSV/PDF risk report |

**API Docs:** http://localhost:8000/docs (Swagger UI)

---

## 📐 Database Schema

```sql
users → portfolios → positions
            ↓
       risk_metrics (TimescaleDB)
       
experiments → sessions → events (TimescaleDB)
                    ↓
              prepost_responses
```

---

## 🧪 Experimental Design

### Arms
| Arm | Visualization | Expected Effect |
|-----|--------------|-----------------|
| Control | Text-only VaR/CVaR table | Baseline |
| Intervention A | Simple return histogram | Moderate calibration improvement |
| Intervention B | Full interactive dashboard | Strongest calibration improvement |

### Metrics
- **ΔMAE** — Change in Mean Absolute Error vs true VaR
- **Cohen's d** — Effect size for inter-arm comparison
- **Calibration Error** — Expected Calibration Error (ECE)
- **Decision Change Rate** — % users who updated estimate by >5%
- **Time-to-Decision** — From visualization presentation to post-test submission

---

## 📊 Sample Portfolio

Demo portfolio is pre-loaded:
- **Total Value:** ~$49,766
- **7 positions:** AAPL, MSFT, BND, GLD, SPY, QQQ, VNQ
- **VaR 95% (1d):** ~$1,600 (3.2%)
- **Max Drawdown:** ~18%
- **Sharpe Ratio:** 1.24

Load your own via CSV upload (Dashboard → Import) or POST to `/upload_portfolio`.

---

## 🔬 Research Output

The behavioral experiment module is designed for academic publication:
- Pre-registered experiment structure
- Exportable raw data (CSV) per experiment
- Automated statistical reporting (Cohen's d, CIs, p-values)
- Uplift modeling for causal inference
- Session-level behavioral logs for qualitative analysis

---

## 🔧 Configuration

```bash
# backend/.env
DATABASE_URL=postgresql://risklens:pass@localhost:5432/risklens
ENV=development
RISK_FREE_RATE=0.05
N_MONTE_CARLO=10000
EVT_THRESHOLD_QUANTILE=0.05

# frontend/.env
VITE_API_URL=http://localhost:8000
```

---

## 📜 License

MIT License — see LICENSE file.

Built for research on behavioral finance and retail investor risk perception.
