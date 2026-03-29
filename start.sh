#!/bin/bash
# RiskLens v2.0 - Quick Start (No Docker Required)
# Runs SQLite backend + React frontend locally

set -e
echo "🚀 RiskLens v2.0 - Quick Start"
echo "================================"

# Check prerequisites
command -v python3 >/dev/null 2>&1 || { echo "❌ Python 3.10+ required"; exit 1; }
command -v node >/dev/null 2>&1 || { echo "❌ Node.js 18+ required"; exit 1; }

# ── Backend Setup ────────────────────────────────────────────────────────────
echo ""
echo "📦 Setting up Python backend..."
cd backend

if [ ! -d "venv" ]; then
    python3 -m venv venv
fi

source venv/bin/activate
pip install -q -r requirements.txt
echo "✓ Backend dependencies installed"

mkdir -p data

# Start backend in background
uvicorn main:app --host 0.0.0.0 --port 8000 --reload &
BACKEND_PID=$!
echo "✓ Backend running on http://localhost:8000 (PID: $BACKEND_PID)"

cd ..

# ── Frontend Setup ────────────────────────────────────────────────────────────
echo ""
echo "📦 Setting up React frontend..."
cd frontend

if [ ! -d "node_modules" ]; then
    npm install --silent
fi

echo "✓ Frontend dependencies installed"
npm run dev &
FRONTEND_PID=$!
echo "✓ Frontend running on http://localhost:3000 (PID: $FRONTEND_PID)"

cd ..

# ── Summary ──────────────────────────────────────────────────────────────────
echo ""
echo "======================================"
echo "✅ RiskLens v2.0 is running!"
echo "======================================"
echo ""
echo "  🌐 App:     http://localhost:3000"
echo "  🔧 API:     http://localhost:8000"
echo "  📖 Docs:    http://localhost:8000/docs"
echo ""
echo "Press Ctrl+C to stop all services"
echo ""

# Wait for interrupt
trap "kill $BACKEND_PID $FRONTEND_PID 2>/dev/null; echo ''; echo '✓ Stopped'; exit 0" INT
wait
