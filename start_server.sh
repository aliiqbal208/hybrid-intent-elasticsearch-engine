#!/bin/bash

echo "🚀 Starting Intent Search FastAPI Server..."
echo "=========================================="

# Check if virtual environment exists
if [ ! -d "venv" ]; then
    echo "📦 Creating virtual environment..."
    python3 -m venv venv
fi

# Activate virtual environment
echo "🧩 Loading environment variables (.env if present)..."
if [ -f .env ]; then
    # shellcheck disable=SC2046
    export $(grep -v '^#' .env | xargs)
fi

echo "🔧 Activating virtual environment..."
source venv/bin/activate

# Install/update dependencies
echo "📥 Installing dependencies..."
pip install -r requirements.txt

# Start the server
PORT=${APP_PORT_LOCAL:-8001}
echo "🌐 Starting FastAPI server on http://localhost:${PORT}"
echo "📚 API documentation will be available at http://localhost:${PORT}/docs"
echo "🔄 Press Ctrl+C to stop the server"
echo ""

cd intent_search_api
uvicorn app.main:app --host 0.0.0.0 --port ${PORT}

