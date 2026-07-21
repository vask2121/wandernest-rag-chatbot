import pytest
from unittest.mock import MagicMock, patch
import src.search_engine as search_engine_module
from src.search_engine import TravelSearchEngine
from langchain_core.documents import Document

@pytest.fixture(autouse=True)
def mock_config():
    with patch("src.config.Config") as MockConfig:
        MockConfig.AZURE_OPENAI_API_KEY = "fake-key"
        MockConfig.AZURE_OPENAI_ENDPOINT = "https://fake.openai.azure.com/"
        MockConfig.AZURE_OPENAI_DEPLOYMENT_NAME = "gpt-4o"
        MockConfig.AZURE_SEARCH_ENDPOINT = "https://fake.search.windows.net"
        MockConfig.AZURE_SEARCH_KEY = "fake-key"
        MockConfig.MLFLOW_TRACKING_URI = None
        yield MockConfig

class TestTravelSearchEngine:
    @patch("src.search_engine.AzureChatOpenAI")
    @patch("src.search_engine.AzureOpenAIEmbeddings")
    @patch("src.search_engine.get_vector_store")
    def test_initialization(self, mock_store, mock_embed, mock_chat):
        engine = TravelSearchEngine()
        assert engine is not None

    @patch("src.search_engine.AzureChatOpenAI")
    @patch("src.search_engine.AzureOpenAIEmbeddings")
    @patch("src.search_engine.get_vector_store")
    def test_search_by_text(self, mock_store, mock_embed, mock_chat):
        # Mock vector store
        mock_vector_store = MagicMock()
        mock_store.return_value = mock_vector_store
        mock_vector_store.similarity_search.return_value = [
            MagicMock(page_content="Baggage allowance is 23kg", metadata={"source": "policy.pdf"})
        ]
        
        # Mock governance gate
        with patch("src.search_engine.GovernanceGate") as MockGate:
            mock_gate_instance = MagicMock()
            MockGate.return_value = mock_gate_instance
            mock_gate_instance.validate_input.return_value = {"passed": True, "violations": []}
            
            engine = TravelSearchEngine()
            results, query = engine.search_by_text("baggage rules", k=3)
            
            assert len(results) > 0
            assert query == "baggage rules"

    @patch("src.search_engine.AzureChatOpenAI")
    @patch("src.search_engine.AzureOpenAIEmbeddings")
    @patch("src.search_engine.get_vector_store")
    def test_search_by_text_populates_store_when_empty(self, mock_store, mock_embed, mock_chat):
        mock_vector_store = MagicMock()
        mock_store.return_value = mock_vector_store
        mock_vector_store.similarity_search.side_effect = [[], [MagicMock(page_content="Baggage allowance is 23kg", metadata={"source": "policy.pdf"})]]

        with patch("src.search_engine.GovernanceGate") as MockGate, patch.object(search_engine_module, "TravelDataLoader") as MockLoader:
            mock_gate_instance = MagicMock()
            MockGate.return_value = mock_gate_instance
            mock_gate_instance.validate_input.return_value = {"passed": True, "violations": []}

            mock_loader = MockLoader.return_value
            mock_loader.load_all_travel_documents.return_value = [
                Document(page_content="Baggage allowance is 23kg", metadata={"source": "policy.pdf"})
            ]
            mock_loader.split_documents.return_value = [
                Document(page_content="Baggage allowance is 23kg", metadata={"source": "policy.pdf"})
            ]

            engine = TravelSearchEngine()
            results, query = engine.search_by_text("baggage rules", k=3)

            assert len(results) > 0
            mock_vector_store.add_documents.assert_called_once()
            assert query == "baggage rules"