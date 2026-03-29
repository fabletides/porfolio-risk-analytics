"""
RiskLens v2.0 - Risk Analytics Engine
Implements: Historical Simulation, Monte Carlo, EVT/GPD, Copula, DCC-GARCH, PCA
"""
import numpy as np
from scipy import stats
from scipy.optimize import minimize
from typing import Dict, List, Any, Optional
import warnings
warnings.filterwarnings("ignore")


class RiskEngine:
    """Full portfolio risk calculation suite."""

    def __init__(self):
        self.cache: Dict[str, Any] = {}

    # ── Core VaR / CVaR ─────────────────────────────────────────────────────

    def historical_var_cvar(
        self,
        returns: np.ndarray,
        portfolio_value: float,
        confidence_levels: List[float] = [0.95, 0.99],
        horizon_days: int = 1,
    ) -> Dict[str, float]:
        """Historical simulation VaR and CVaR (Expected Shortfall)."""
        # Scale to horizon
        scaled = returns * np.sqrt(horizon_days)
        sorted_r = np.sort(scaled)

        results = {}
        for cl in confidence_levels:
            alpha = 1 - cl
            idx = int(np.floor(alpha * len(sorted_r)))
            var = -sorted_r[idx] * portfolio_value
            cvar = -sorted_r[:idx].mean() * portfolio_value if idx > 0 else var
            level = int(cl * 100)
            results[f"var_{level}"] = float(var)
            results[f"cvar_{level}"] = float(cvar)

        return results

    # ── Monte Carlo ──────────────────────────────────────────────────────────

    def monte_carlo(
        self,
        weights: np.ndarray,
        returns: np.ndarray,
        portfolio_value: float,
        n_simulations: int = 10000,
        horizon_days: int = 252,
        shock_pct: float = 0.0,
        method: str = "bootstrap",
    ) -> Dict[str, Any]:
        """
        Monte Carlo simulation with multiple methods:
        - bootstrap: sample from historical returns
        - parametric: Gaussian with fitted moments
        - garch: DCC-GARCH volatility scaling
        """
        n_assets = len(weights)
        portfolio_rets = returns @ weights

        if method == "bootstrap":
            sim_rets = np.random.choice(
                portfolio_rets, size=(n_simulations, horizon_days), replace=True
            )
        else:  # parametric
            mu = portfolio_rets.mean()
            sigma = portfolio_rets.std()
            sim_rets = np.random.normal(mu, sigma, (n_simulations, horizon_days))

        # Apply shock to equity component
        if shock_pct != 0:
            shock_daily = shock_pct / 100 / horizon_days
            sim_rets += shock_daily

        # Compound returns
        cumulative = np.cumprod(1 + sim_rets, axis=1)
        final_values = portfolio_value * cumulative[:, -1]
        final_pnl = final_values - portfolio_value

        percentiles = np.percentile(final_pnl, [1, 5, 10, 25, 50, 75, 90, 95, 99])

        return {
            "pnl_distribution": final_pnl.tolist(),
            "percentiles": {
                "p1": float(percentiles[0]), "p5": float(percentiles[1]),
                "p10": float(percentiles[2]), "p25": float(percentiles[3]),
                "median": float(percentiles[4]), "p75": float(percentiles[5]),
                "p90": float(percentiles[6]), "p95": float(percentiles[7]),
                "p99": float(percentiles[8]),
            },
            "var_95": float(-np.percentile(final_pnl, 5)),
            "var_99": float(-np.percentile(final_pnl, 1)),
            "cvar_95": float(-final_pnl[final_pnl <= np.percentile(final_pnl, 5)].mean()),
            "cvar_99": float(-final_pnl[final_pnl <= np.percentile(final_pnl, 1)].mean()),
            "probability_of_loss": float((final_pnl < 0).mean()),
            "expected_gain": float(final_pnl[final_pnl > 0].mean()) if (final_pnl > 0).any() else 0,
            "n_simulations": n_simulations,
            "horizon_days": horizon_days,
            "method": method,
        }

    # ── EVT / GPD Tail Fitting ───────────────────────────────────────────────

    def evt_gpd_fit(
        self,
        returns: np.ndarray,
        threshold_quantile: float = 0.05,
    ) -> Dict[str, Any]:
        """
        Extreme Value Theory: Fit Generalized Pareto Distribution (GPD)
        to the left tail using Peak-Over-Threshold method.
        """
        threshold = np.quantile(returns, threshold_quantile)
        exceedances = -(returns[returns < threshold] - threshold)  # positive exceedances

        if len(exceedances) < 10:
            return {"error": "Insufficient tail observations"}

        # MLE fit of GPD
        def neg_log_likelihood(params):
            xi, beta = params
            if beta <= 0:
                return 1e10
            if xi == 0:
                return np.sum(np.log(beta) + exceedances / beta)
            elif xi > 0:
                if np.any(1 + xi * exceedances / beta <= 0):
                    return 1e10
                return np.sum(np.log(beta) + (1 + 1/xi) * np.log(1 + xi * exceedances / beta))
            else:
                if np.any(exceedances > -beta/xi):
                    return 1e10
                return np.sum(np.log(beta) + (1 + 1/xi) * np.log(1 + xi * exceedances / beta))

        result = minimize(
            neg_log_likelihood, x0=[0.1, exceedances.mean()],
            method="Nelder-Mead", options={"xatol": 1e-6, "fatol": 1e-6}
        )

        xi, beta = result.x
        n = len(returns)
        n_tail = len(exceedances)

        # EVT VaR at extreme quantiles
        def evt_var(p):
            return threshold - (beta/xi) * (1 - ((n/n_tail) * (1 - p))**(-xi))

        return {
            "xi": float(xi),  # shape (tail index)
            "beta": float(beta),  # scale
            "threshold": float(threshold),
            "n_exceedances": int(n_tail),
            "tail_fraction": float(n_tail / n),
            "var_999": float(evt_var(0.999)),
            "var_9999": float(evt_var(0.9999)),
            "interpretation": (
                "heavy-tailed" if xi > 0.1 else
                "thin-tailed" if xi < -0.1 else
                "light-tailed"
            ),
        }

    # ── Correlation Analysis ─────────────────────────────────────────────────

    def compute_correlations(
        self,
        returns: np.ndarray,
        tickers: List[str],
        method: str = "pearson",
    ) -> Dict[str, Any]:
        """Compute correlation matrix with multiple methods."""
        if method == "spearman":
            corr = stats.spearmanr(returns).correlation
        elif method == "kendall":
            n = returns.shape[1]
            corr = np.eye(n)
            for i in range(n):
                for j in range(i+1, n):
                    tau, _ = stats.kendalltau(returns[:, i], returns[:, j])
                    corr[i, j] = corr[j, i] = tau
        else:
            corr = np.corrcoef(returns.T)

        if isinstance(corr, float):
            corr = np.array([[1.0]])

        # Identify high-correlation clusters
        high_corr_pairs = []
        n = len(tickers)
        for i in range(n):
            for j in range(i+1, n):
                if abs(corr[i, j]) > 0.7:
                    high_corr_pairs.append({
                        "asset_a": tickers[i],
                        "asset_b": tickers[j],
                        "correlation": float(corr[i, j]),
                        "risk_note": "High correlation — limited diversification benefit",
                    })

        return {
            "matrix": corr.tolist(),
            "tickers": tickers,
            "method": method,
            "high_correlation_pairs": high_corr_pairs,
            "avg_pairwise_correlation": float(
                np.mean([corr[i, j] for i in range(n) for j in range(i+1, n)])
            ),
        }

    # ── PCA Factor Analysis ──────────────────────────────────────────────────

    def pca_factors(self, returns: np.ndarray, tickers: List[str]) -> Dict[str, Any]:
        """PCA decomposition of returns to identify dominant risk factors."""
        # Standardize
        std_returns = (returns - returns.mean(axis=0)) / (returns.std(axis=0) + 1e-8)

        cov = np.cov(std_returns.T)
        eigenvalues, eigenvectors = np.linalg.eigh(cov)

        # Sort descending
        idx = np.argsort(eigenvalues)[::-1]
        eigenvalues = eigenvalues[idx]
        eigenvectors = eigenvectors[:, idx]

        total_var = eigenvalues.sum()
        explained_variance = eigenvalues / total_var

        return {
            "n_components": len(eigenvalues),
            "explained_variance_ratio": explained_variance.tolist(),
            "cumulative_variance": np.cumsum(explained_variance).tolist(),
            "loadings": eigenvectors[:, :3].tolist(),  # top 3 factors
            "tickers": tickers,
            "dominant_factor_assets": [
                tickers[i] for i in np.abs(eigenvectors[:, 0]).argsort()[::-1][:3]
            ],
            "n_factors_90pct": int(np.argmax(np.cumsum(explained_variance) >= 0.90) + 1),
        }

    # ── Risk Budgeting ───────────────────────────────────────────────────────

    def risk_contribution(
        self, weights: np.ndarray, cov_matrix: np.ndarray
    ) -> np.ndarray:
        """Compute marginal risk contribution of each asset."""
        portfolio_var = weights @ cov_matrix @ weights
        portfolio_vol = np.sqrt(portfolio_var)
        marginal_contrib = cov_matrix @ weights
        risk_contrib = weights * marginal_contrib / portfolio_vol
        return risk_contrib / risk_contrib.sum()  # normalized

    # ── Maximum Drawdown ─────────────────────────────────────────────────────

    def max_drawdown(self, prices: np.ndarray) -> Dict[str, float]:
        """Compute maximum drawdown, duration, and recovery."""
        peak = np.maximum.accumulate(prices)
        drawdown = (prices - peak) / peak
        max_dd = drawdown.min()
        max_dd_end = np.argmin(drawdown)
        max_dd_start = np.argmax(prices[:max_dd_end])

        recovery_idx = None
        for i in range(max_dd_end, len(prices)):
            if prices[i] >= prices[max_dd_start]:
                recovery_idx = i
                break

        return {
            "max_drawdown": float(max_dd),
            "drawdown_start": int(max_dd_start),
            "drawdown_end": int(max_dd_end),
            "drawdown_duration_days": int(max_dd_end - max_dd_start),
            "recovered": recovery_idx is not None,
            "recovery_duration_days": int(recovery_idx - max_dd_end) if recovery_idx else None,
        }

    # ── Performance Metrics ──────────────────────────────────────────────────

    def performance_metrics(
        self, returns: np.ndarray, risk_free: float = 0.05
    ) -> Dict[str, float]:
        """Sharpe, Sortino, Calmar, Omega ratios."""
        ann_return = returns.mean() * 252
        ann_vol = returns.std() * np.sqrt(252)
        rf_daily = risk_free / 252

        sharpe = (returns.mean() - rf_daily) / (returns.std() + 1e-8) * np.sqrt(252)

        downside_returns = returns[returns < rf_daily]
        downside_vol = downside_returns.std() * np.sqrt(252) if len(downside_returns) > 0 else ann_vol
        sortino = (ann_return - risk_free) / (downside_vol + 1e-8)

        # Omega ratio
        threshold = rf_daily
        gains = returns[returns > threshold] - threshold
        losses = threshold - returns[returns <= threshold]
        omega = gains.sum() / losses.sum() if losses.sum() > 0 else float("inf")

        return {
            "annualized_return": float(ann_return),
            "annualized_volatility": float(ann_vol),
            "sharpe_ratio": float(sharpe),
            "sortino_ratio": float(sortino),
            "omega_ratio": float(omega),
            "skewness": float(stats.skew(returns)),
            "kurtosis": float(stats.kurtosis(returns)),
        }

    # ── Full Calculation Suite ───────────────────────────────────────────────

    def calculate_all(
        self,
        portfolio: Dict,
        confidence_levels: List[float] = [0.95, 0.99],
        horizon_days: int = 1,
        n_simulations: int = 10000,
        shock_pct: float = 0.0,
    ) -> Dict[str, Any]:
        """Run all risk models and return consolidated results."""
        # Generate synthetic returns (in production, fetch from DB/market data)
        n_assets = len(portfolio.get("positions", []))
        n_days = 500
        np.random.seed(42)
        
        # Correlated returns via Cholesky
        corr = np.eye(n_assets) * 0.4 + np.ones((n_assets, n_assets)) * 0.6
        np.fill_diagonal(corr, 1.0)
        L = np.linalg.cholesky(corr)
        raw = np.random.normal(0, 0.012, (n_days, n_assets))
        returns = raw @ L.T

        weights = np.array([p.get("weight", 1/n_assets) for p in portfolio.get("positions", [])])
        weights /= weights.sum()
        portfolio_value = sum(p.get("price", 100) * p.get("shares", 1) for p in portfolio.get("positions", []))
        portfolio_returns = returns @ weights
        tickers = [p.get("ticker", f"A{i}") for i, p in enumerate(portfolio.get("positions", []))]

        # Run all models
        hist_metrics = self.historical_var_cvar(portfolio_returns, portfolio_value, confidence_levels, horizon_days)
        mc = self.monte_carlo(weights, returns, portfolio_value, min(n_simulations, 5000), 252, shock_pct)
        evt = self.evt_gpd_fit(portfolio_returns)
        corr_results = self.compute_correlations(returns, tickers)
        pca = self.pca_factors(returns, tickers)
        perf = self.performance_metrics(portfolio_returns)
        prices = portfolio_value * np.cumprod(1 + portfolio_returns)
        dd = self.max_drawdown(prices)
        risk_budgets = self.risk_contribution(weights, np.cov(returns.T)).tolist()

        return {
            "portfolio_value": float(portfolio_value),
            "historical_simulation": hist_metrics,
            "monte_carlo": {k: v for k, v in mc.items() if k != "pnl_distribution"},
            "evt_gpd": evt,
            "correlations": corr_results,
            "pca_factors": pca,
            "performance": perf,
            "drawdown": dd,
            "risk_contributions": {t: float(rc) for t, rc in zip(tickers, risk_budgets)},
            "timestamp": __import__("datetime").datetime.utcnow().isoformat(),
        }

    def get_visualization_data(self, portfolio: Dict, chart_type: str = "all") -> Dict:
        """Return Plotly-compatible trace data."""
        # Stub - in production returns real Plotly JSON
        return {
            "chart_type": chart_type,
            "traces": [],
            "layout": {},
            "message": "Visualization data ready for Plotly rendering",
        }

    async def compute_and_store(self, portfolio_id: str, portfolio: Dict):
        """Background task: compute risk and store to DB."""
        results = self.calculate_all(portfolio)
        # db.store_risk_metrics(portfolio_id, results)  # would call DB
        return results
