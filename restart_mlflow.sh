
#!/bin/bash
# Restart MLflow Server Script

echo "Restarting MLflow Server..."
MLFLOW_PYTHON="/workspaces/wandernest-rag-chatbot/.venv/bin/python"
MLFLOW_ALLOWED_HOSTS="localhost,localhost:5000,127.0.0.1,127.0.0.1:5000"
MLFLOW_CORS_ORIGINS="http://localhost:5000"

if [[ "${CODESPACES:-false}" == "true" && -n "${CODESPACE_NAME:-}" && -n "${GITHUB_CODESPACES_PORT_FORWARDING_DOMAIN:-}" ]]; then
    CODESPACE_HOST="${CODESPACE_NAME}-5000.${GITHUB_CODESPACES_PORT_FORWARDING_DOMAIN}"
    MLFLOW_ALLOWED_HOSTS="${MLFLOW_ALLOWED_HOSTS},${CODESPACE_HOST}"
    MLFLOW_CORS_ORIGINS="${MLFLOW_CORS_ORIGINS},https://${CODESPACE_HOST}"
fi

# Step 1: Kill existing MLflow processes
echo "Stopping existing MLflow processes..."
pkill -f "mlflow server" || true
pkill -f "mlflow.server.fastapi_app" || true
lsof -ti tcp:5000 | xargs -r kill -9 || true
sleep 1

# Step 2: Start fresh MLflow server
echo "Starting MLflow server on http://localhost:5000..."
nohup "$MLFLOW_PYTHON" -m mlflow server \
    --host 0.0.0.0 \
    --port 5000 \
    --allowed-hosts "${MLFLOW_ALLOWED_HOSTS}" \
    --cors-allowed-origins "${MLFLOW_CORS_ORIGINS}" \
    > mlflow.log 2>&1 &

# Check if server is running
if curl -s http://localhost:5000/health > /dev/null 2>&1; then
    echo "✅ MLflow server started successfully!"
    echo "   Dashboard: http://localhost:5000"
    echo "   Logs: mlflow.log"
else
    echo "⚠️ MLflow server may still be starting. Check mlflow.log for details."
fi