"""
Basic unit tests for the LLMOps pipeline.
Add more comprehensive tests as needed.
"""
import pytest
from langchain_core.messages import AIMessage
from src.config import Config
from governance.governance_gate import GovernanceGate
from governance.safety_validator import SafetyValidator


def test_config_loaded():
    """Test that configuration values are loaded."""
    assert Config.AZURE_OPENAI_API_KEY is not None
    assert Config.AZURE_OPENAI_ENDPOINT is not None


def test_vector_store_type():
    """Test vector store type configuration."""
    assert Config.VECTOR_STORE_TYPE in ["chroma", "azure_search"]


def test_mlflow_config():
    """Test MLflow configuration."""
    assert Config.MLFLOW_TRACKING_URI is not None
    assert Config.MLFLOW_EXPERIMENT_NAME is not None


def test_mlflow_falls_back_to_local_tracking_when_server_unavailable():
    """Test that MLflow uses a local file backend when no tracking server is reachable."""
    from src.monitoring import resolve_mlflow_tracking_uri

    assert resolve_mlflow_tracking_uri("http://localhost:5000", reachable=False) == "file:./mlruns"


def test_governance_gate_handles_safe_input_without_error():
    """Test that governance validation returns a normal result for harmless text."""
    gate = GovernanceGate()
    result = gate.validate_input("What are the baggage rules for international flights?")

    assert "passed" in result
    assert isinstance(result["passed"], bool)
    assert isinstance(result["violations"], list)


def test_safety_validator_accepts_ai_message_without_error():
    """Test that safety validation can handle LangChain AIMessage outputs."""
    validator = SafetyValidator()
    result = validator.validate(AIMessage(content="This is a safe travel answer."))

    assert isinstance(result["is_safe"], bool)
    assert isinstance(result["flags"], list)


def test_safety_validator_accepts_dict_payload_without_error():
    """Test that safety validation can handle dict-shaped response payloads."""
    validator = SafetyValidator()
    result = validator.validate({"content": [{"type": "text", "text": "This is a safe travel answer."}]})

    assert isinstance(result["is_safe"], bool)
    assert isinstance(result["flags"], list)
