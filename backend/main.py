"""
RiskLens v2.0 - FastAPI Backend
Portfolio Risk Analytics + Behavioral Finance Engine
"""
from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from typing import Optional, List, Dict, Any
import uvicorn
import json
import io
import csv
from datetime import datetime

from risk.engine import RiskEngine
from risk.behavioral import BehavioralEngine
from db.database import Database

app = FastAPI(title="RiskLens v2.0", version="2.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://localhost:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

db = Database()
risk_engine = RiskEngine()
behavioral_engine = BehavioralEngine()


# ── Models ──────────────────────────────────────────────────────────────────

class Position(BaseModel):
    ticker: str
    weight: float
    shares: float
    price: float
    instrument_type: str = "equity"


class Portfolio(BaseModel):
    name: str
    currency: str = "USD"
    positions: List[Position]
    user_id: Optional[str] = None


class RiskRequest(BaseModel):
    portfolio_id: str
    confidence_levels: List[float] = [0.95, 0.99]
    horizon_days: int = 1
    n_simulations: int = 10000
    shock_pct: float = 0.0


class BehavioralEvent(BaseModel):
    session_id: str
    user_id: Optional[str] = None
    portfolio_id: Optional[str] = None
    experiment_id: Optional[str] = None
    event_type: str
    payload: Dict[str, Any] = {}


class PrePostResponse(BaseModel):
    session_id: str
    question_id: str
    before_value: float
    after_value: float
    arm: str


class ExperimentCreate(BaseModel):
    name: str
    arms: List[str]
    description: str = ""


# ── API Endpoints ────────────────────────────────────────────────────────────

@app.get("/health")
async def health():
    return {"status": "ok", "version": "2.0.0", "timestamp": datetime.utcnow().isoformat()}


@app.post("/upload_portfolio")
async def upload_portfolio(portfolio: Portfolio, background_tasks: BackgroundTasks):
    """Upload portfolio, persist to DB, trigger async risk calculation."""
    portfolio_id = db.create_portfolio(portfolio.dict())
    background_tasks.add_task(risk_engine.compute_and_store, portfolio_id, portfolio.dict())
    return {
        "portfolio_id": portfolio_id,
        "status": "created",
        "positions": len(portfolio.positions),
        "message": "Risk calculation queued"
    }


@app.post("/calculate_risk")
async def calculate_risk(req: RiskRequest):
    """
    Compute full risk suite:
    - Historical Simulation VaR/CVaR
    - Monte Carlo (bootstrapped + parametric)
    - EVT GPD tail fitting
    - Copula correlations
    - Factor model PCA
    """
    portfolio = db.get_portfolio(req.portfolio_id)
    if not portfolio:
        raise HTTPException(status_code=404, detail="Portfolio not found")

    results = risk_engine.calculate_all(
        portfolio=portfolio,
        confidence_levels=req.confidence_levels,
        horizon_days=req.horizon_days,
        n_simulations=req.n_simulations,
        shock_pct=req.shock_pct,
    )
    db.store_risk_metrics(req.portfolio_id, results)
    return results


@app.get("/get_visualization_data/{portfolio_id}")
async def get_visualization_data(portfolio_id: str, chart_type: str = "all"):
    """Return Plotly-ready JSON for frontend charts."""
    portfolio = db.get_portfolio(portfolio_id)
    if not portfolio:
        raise HTTPException(status_code=404, detail="Portfolio not found")

    return risk_engine.get_visualization_data(portfolio, chart_type)


@app.post("/log_event")
async def log_event(event: BehavioralEvent):
    """Store behavioral event to clickstream DB."""
    event_id = db.log_event(event.dict())
    return {"event_id": event_id, "status": "logged"}


@app.post("/prepost_test")
async def prepost_test(response: PrePostResponse):
    """Store pre/post test response and compute calibration metrics."""
    result = behavioral_engine.process_prepost(response.dict())
    db.store_prepost(response.dict())
    return result


@app.get("/experiment/{experiment_id}/results")
async def experiment_results(experiment_id: str):
    """Compute A/B test metrics: Cohen's d, ΔMAE, calibration error."""
    results = behavioral_engine.compute_experiment_results(experiment_id)
    return results


@app.post("/experiments")
async def create_experiment(exp: ExperimentCreate):
    """Create a new behavioral experiment."""
    exp_id = db.create_experiment(exp.dict())
    return {"experiment_id": exp_id, "status": "created"}


@app.get("/experiments")
async def list_experiments():
    return db.list_experiments()


@app.get("/export_report/{portfolio_id}")
async def export_report(portfolio_id: str, format: str = "csv"):
    """Export risk report as CSV or PDF."""
    portfolio = db.get_portfolio(portfolio_id)
    if not portfolio:
        raise HTTPException(status_code=404, detail="Portfolio not found")

    metrics = db.get_latest_risk_metrics(portfolio_id)
    events = db.get_session_events(portfolio_id)

    if format == "csv":
        output = io.StringIO()
        writer = csv.writer(output)
        writer.writerow(["RiskLens v2.0 - Portfolio Risk Report"])
        writer.writerow(["Generated", datetime.utcnow().isoformat()])
        writer.writerow([])
        writer.writerow(["RISK METRICS"])
        if metrics:
            for k, v in metrics.items():
                writer.writerow([k, v])
        writer.writerow([])
        writer.writerow(["BEHAVIORAL EVENTS", len(events)])
        output.seek(0)
        return StreamingResponse(
            iter([output.getvalue()]),
            media_type="text/csv",
            headers={"Content-Disposition": f"attachment; filename=risk_report_{portfolio_id}.csv"}
        )

    # PDF generation placeholder (would use reportlab in production)
    raise HTTPException(status_code=400, detail="Use format=csv for now")


@app.get("/portfolios/{user_id}")
async def user_portfolios(user_id: str):
    return db.get_user_portfolios(user_id)


@app.get("/behavioral_summary/{session_id}")
async def behavioral_summary(session_id: str):
    """Return session analytics: event counts, time-to-decision, engagement score."""
    return behavioral_engine.session_summary(session_id)


if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
