-- RiskLens v2.0 - PostgreSQL + TimescaleDB Production Schema
-- Run with: psql -d risklens -f schema.sql

-- Enable TimescaleDB extension for time-series data
CREATE EXTENSION IF NOT EXISTS timescaledb CASCADE;
CREATE EXTENSION IF NOT EXISTS "uuid-ossp";

-- ── Users ────────────────────────────────────────────────────────────────────

CREATE TABLE IF NOT EXISTS users (
    id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    email VARCHAR(255) UNIQUE,
    country VARCHAR(3),
    consent BOOLEAN DEFAULT false,
    persona VARCHAR(50),  -- overconfident | loss_averse | conservative | informed
    created_at TIMESTAMPTZ DEFAULT NOW()
);

CREATE INDEX idx_users_email ON users(email);
CREATE INDEX idx_users_persona ON users(persona);

-- ── Portfolios ────────────────────────────────────────────────────────────────

CREATE TABLE IF NOT EXISTS portfolios (
    id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    user_id UUID REFERENCES users(id),
    name VARCHAR(255),
    currency VARCHAR(3) DEFAULT 'USD',
    total_value DECIMAL(15,2),
    created_at TIMESTAMPTZ DEFAULT NOW(),
    updated_at TIMESTAMPTZ DEFAULT NOW()
);

CREATE INDEX idx_portfolios_user ON portfolios(user_id);

-- ── Positions ─────────────────────────────────────────────────────────────────

CREATE TABLE IF NOT EXISTS positions (
    id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    portfolio_id UUID REFERENCES portfolios(id) ON DELETE CASCADE,
    ticker VARCHAR(20) NOT NULL,
    name VARCHAR(255),
    weight DECIMAL(8,6),
    shares DECIMAL(15,4),
    price DECIMAL(12,4),
    value DECIMAL(15,2),
    instrument_type VARCHAR(50) DEFAULT 'equity',  -- equity|bond|etf|reit|commodity|crypto
    sector VARCHAR(100),
    currency VARCHAR(3) DEFAULT 'USD'
);

CREATE INDEX idx_positions_portfolio ON positions(portfolio_id);
CREATE INDEX idx_positions_ticker ON positions(ticker);

-- ── Price Time Series (TimescaleDB hypertable) ─────────────────────────────────

CREATE TABLE IF NOT EXISTS prices (
    ticker VARCHAR(20) NOT NULL,
    ts TIMESTAMPTZ NOT NULL,
    price DECIMAL(12,4),
    volume BIGINT,
    open DECIMAL(12,4),
    high DECIMAL(12,4),
    low DECIMAL(12,4),
    close DECIMAL(12,4),
    PRIMARY KEY (ticker, ts)
);

SELECT create_hypertable('prices', 'ts', if_not_exists => TRUE);
CREATE INDEX idx_prices_ticker ON prices(ticker, ts DESC);

-- ── Risk Metrics Time Series ────────────────────────────────────────────────────

CREATE TABLE IF NOT EXISTS risk_metrics (
    id UUID DEFAULT uuid_generate_v4(),
    portfolio_id UUID REFERENCES portfolios(id),
    ts TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    var_95 DECIMAL(15,2),
    var_99 DECIMAL(15,2),
    cvar_95 DECIMAL(15,2),
    cvar_99 DECIMAL(15,2),
    max_drawdown DECIMAL(8,6),
    sharpe DECIMAL(8,4),
    sortino DECIMAL(8,4),
    volatility DECIMAL(8,6),
    beta DECIMAL(8,4),
    json_details JSONB,
    PRIMARY KEY (portfolio_id, ts)
);

SELECT create_hypertable('risk_metrics', 'ts', if_not_exists => TRUE);
CREATE INDEX idx_risk_portfolio ON risk_metrics(portfolio_id, ts DESC);

-- ── Behavioral Experiments ───────────────────────────────────────────────────

CREATE TABLE IF NOT EXISTS experiments (
    id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    name VARCHAR(255),
    description TEXT,
    arms_json JSONB,  -- {"control": {...}, "intervention_a": {...}, ...}
    status VARCHAR(20) DEFAULT 'active',  -- active|paused|completed
    start_at TIMESTAMPTZ DEFAULT NOW(),
    end_at TIMESTAMPTZ,
    target_n_per_arm INTEGER DEFAULT 100,
    created_by UUID REFERENCES users(id)
);

-- ── Sessions ──────────────────────────────────────────────────────────────────

CREATE TABLE IF NOT EXISTS sessions (
    id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    user_id UUID REFERENCES users(id),
    portfolio_id UUID REFERENCES portfolios(id),
    experiment_id UUID REFERENCES experiments(id),
    arm VARCHAR(50),
    started_at TIMESTAMPTZ DEFAULT NOW(),
    ended_at TIMESTAMPTZ,
    device_type VARCHAR(50),
    country VARCHAR(3)
);

CREATE INDEX idx_sessions_user ON sessions(user_id);
CREATE INDEX idx_sessions_experiment ON sessions(experiment_id, arm);

-- ── Clickstream Events (TimescaleDB) ────────────────────────────────────────────

CREATE TABLE IF NOT EXISTS events (
    id UUID DEFAULT uuid_generate_v4(),
    session_id UUID REFERENCES sessions(id),
    user_id UUID REFERENCES users(id),
    portfolio_id UUID REFERENCES portfolios(id),
    experiment_id UUID REFERENCES experiments(id),
    event_type VARCHAR(100) NOT NULL,  -- nav_click|shock_slider|corr_click|pre_test|post_test|...
    payload_json JSONB DEFAULT '{}',
    ts TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (id, ts)
);

SELECT create_hypertable('events', 'ts', if_not_exists => TRUE);
CREATE INDEX idx_events_session ON events(session_id, ts);
CREATE INDEX idx_events_user ON events(user_id, ts);
CREATE INDEX idx_events_type ON events(event_type, ts);

-- ── Pre/Post Test Responses ───────────────────────────────────────────────────

CREATE TABLE IF NOT EXISTS prepost_responses (
    id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    session_id UUID REFERENCES sessions(id),
    question_id VARCHAR(100),
    arm VARCHAR(50),
    before_value DECIMAL(10,4),
    after_value DECIMAL(10,4),
    delta DECIMAL(10,4),
    pre_mae DECIMAL(10,4),
    post_mae DECIMAL(10,4),
    time_to_decision_seconds INTEGER,
    ts TIMESTAMPTZ DEFAULT NOW()
);

CREATE INDEX idx_prepost_session ON prepost_responses(session_id);
CREATE INDEX idx_prepost_arm ON prepost_responses(arm);

-- ── Materialized Views for Analytics ─────────────────────────────────────────────

CREATE MATERIALIZED VIEW IF NOT EXISTS experiment_summary AS
SELECT
    e.id AS experiment_id,
    e.name,
    pr.arm,
    COUNT(*) AS n_responses,
    AVG(pr.before_value) AS mean_pre,
    AVG(pr.after_value) AS mean_post,
    AVG(pr.delta) AS mean_delta,
    STDDEV(pr.delta) AS std_delta,
    AVG(pr.pre_mae) AS mean_pre_mae,
    AVG(pr.post_mae) AS mean_post_mae,
    AVG(pr.pre_mae - pr.post_mae) AS mean_mae_improvement,
    AVG(pr.time_to_decision_seconds) AS avg_time_to_decision
FROM experiments e
JOIN sessions s ON s.experiment_id = e.id
JOIN prepost_responses pr ON pr.session_id = s.id
GROUP BY e.id, e.name, pr.arm;

-- Refresh with: REFRESH MATERIALIZED VIEW experiment_summary;

-- ── Sample Data Insert ─────────────────────────────────────────────────────────

INSERT INTO users (email, country, consent, persona) VALUES
    ('demo@risklens.io', 'US', true, 'informed'),
    ('user2@example.com', 'GB', true, 'loss_averse'),
    ('user3@example.com', 'DE', true, 'overconfident')
ON CONFLICT DO NOTHING;

COMMENT ON TABLE events IS 'TimescaleDB hypertable — partitioned by month';
COMMENT ON TABLE prices IS 'TimescaleDB hypertable — OHLCV time series per ticker';
COMMENT ON COLUMN users.persona IS 'Behavioral classification: overconfident | loss_averse | conservative | informed';
COMMENT ON COLUMN experiments.arms_json IS 'JSON config for each experimental arm including visualization type and parameters';
