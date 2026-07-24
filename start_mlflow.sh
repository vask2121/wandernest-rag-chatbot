#!/bin/bash
# Starts a local MLflow server/UI on port 5000
echo "Starting local MLflow server on http://localhost:5000"
MLFLOW_ALLOWED_HOSTS="localhost,localhost:5000,127.0.0.1,127.0.0.1:5000"
MLFLOW_CORS_ORIGINS="http://localhost:5000"

if [[ "${CODESPACES:-false}" == "true" && -n "${CODESPACE_NAME:-}" && -n "${GITHUB_CODESPACES_PORT_FORWARDING_DOMAIN:-}" ]]; then
	CODESPACE_HOST="${CODESPACE_NAME}-5000.${GITHUB_CODESPACES_PORT_FORWARDING_DOMAIN}"
	MLFLOW_ALLOWED_HOSTS="${MLFLOW_ALLOWED_HOSTS},${CODESPACE_HOST}"
	MLFLOW_CORS_ORIGINS="${MLFLOW_CORS_ORIGINS},https://${CODESPACE_HOST}"
fi

exec /workspaces/wandernest-rag-chatbot/.venv/bin/python -m mlflow server \
	--host 0.0.0.0 \
	--port 5000 \
	--allowed-hosts "${MLFLOW_ALLOWED_HOSTS}" \
	--cors-allowed-origins "${MLFLOW_CORS_ORIGINS}"
