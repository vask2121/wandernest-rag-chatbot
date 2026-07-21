"""
Travel Search Engine with RAG
RUBRIC: Search Engine Implementation (13 marks total)
- TravelSearchEngine initialized correctly (4 marks)
- search_by_text performs similarity search (3 marks)
- synthesize_response generates grounded answers (4 marks)
- Governance checks integrated (2 marks)

TASK: Implement RAG search engine with governance integration
"""
import mlflow
from langchain_openai import AzureChatOpenAI, AzureOpenAIEmbeddings
from src.config import Config
from governance.governance_gate import GovernanceGate
from src.vector_store import get_vector_store
from src.data_loader import TravelDataLoader
from guardrails.content_safety import _coerce_text


def _safe_mlflow_call(action, callback):
    """Run an MLflow operation without failing when tracking is unavailable."""
    try:
        return callback()
    except Exception:
        return None


def _run_with_optional_mlflow(run_name, body):
    """Execute a block with MLflow tracking when available, otherwise run it without MLflow."""
    try:
        with mlflow.start_run(run_name=run_name):
            return body()
    except Exception:
        return body()


class TravelSearchEngine:
    """RAG-powered search engine for travel queries"""
    
    def __init__(self):
        """
        Initialize search engine components
        
        HINT: Initialize:
        1. Governance gate
        2. Azure Chat OpenAI (LLM)
        3. Azure OpenAI Embeddings
        4. Vector store using get_vector_store
        """
        # HINT: Initialize governance gate
        self.governance_gate =  GovernanceGate() 
        
        # HINT: Initialize Azure Chat OpenAI LLM
        # Required params: api_key, azure_endpoint, api_version, deployment_name, temperature
        self.llm = AzureChatOpenAI(
            api_key=Config.AZURE_OPENAI_API_KEY,
            azure_endpoint=Config.AZURE_OPENAI_ENDPOINT,
            api_version=Config.AZURE_OPENAI_API_VERSION,
            deployment_name=Config.AZURE_OPENAI_DEPLOYMENT_NAME,
            temperature=1,
        )
        
        # HINT: Initialize Azure OpenAI Embeddings
        # Required params: api_key, azure_endpoint, azure_deployment, api_version
        self.embeddings = AzureOpenAIEmbeddings(
            api_key=Config.AZURE_OPENAI_API_KEY,
            azure_endpoint=Config.AZURE_OPENAI_ENDPOINT,
            azure_deployment=Config.AZURE_OPENAI_EMBEDDING_DEPLOYMENT,
            api_version=Config.AZURE_OPENAI_API_VERSION,
        )
        
        # HINT: Initialize Vector Store using get_vector_store function
        self.vector_store = get_vector_store(self.embeddings)

    def _populate_vector_store_if_needed(self):
        """Load local travel documents into the vector store when it has no content yet."""
        try:
            loader = TravelDataLoader()
            documents = loader.load_all_travel_documents()
            if not documents:
                return False

            chunks = loader.split_documents(documents)
            if not chunks:
                return False

            self.vector_store.add_documents(chunks)
            return True
        except Exception as exc:
            print(f"Warning: could not populate vector store from local documents: {exc}")
            return False

    def search_by_text(self, query_text: str, k: int = 5):
        """
        Search for travel information using a text query
        
        HINT: This method should:
        1. Set MLflow experiment
        2. Start MLflow run
        3. Validate input with governance gate
        4. Perform similarity search on vector store
        5. Log metrics to MLflow
        6. Return results and query
        """
        
        # HINT: Set MLflow experiment name from Config
        _safe_mlflow_call("set_experiment", lambda: mlflow.set_experiment(Config.MLFLOW_EXPERIMENT_NAME))

        return _run_with_optional_mlflow("search_travel_info", lambda: self._search_within_run(query_text, k))

    def _search_within_run(self, query_text, k):
        print(f"DEBUG: Text Query: {query_text}")
        
        # HINT: Validate input using governance gate
        gov_check = self.governance_gate.validate_input(query_text)
        
        if not gov_check['passed']:
            # HINT: Log governance failure event
            _safe_mlflow_call("log_event", lambda: mlflow.log_event("GovernanceCheckFailed", {"violations": gov_check['violations']}))
            return [], "Query blocked by security checks."

        # HINT: Log parameters to MLflow
        _safe_mlflow_call("log_param", lambda: mlflow.log_param("k", k))
        _safe_mlflow_call("log_param", lambda: mlflow.log_param("query_text", query_text))
        
        # HINT: Perform similarity search on vector store
        docs = self.vector_store.similarity_search(query_text, k=k)

        if not docs:
            populated = self._populate_vector_store_if_needed()
            if populated:
                docs = self.vector_store.similarity_search(query_text, k=k)
        
        # HINT: Log metric for number of results
        _safe_mlflow_call("log_metric", lambda: mlflow.log_metric("results_count", len(docs)))
        
        return docs, query_text

    def synthesize_response(self, docs, user_query):
        """
        Generate a conversational response based on retrieved documents
        
        HINT: This method should:
        1. Start MLflow run
        2. Build context from retrieved documents
        3. Create a prompt for the LLM
        4. Generate response using LLM
        5. Validate output with governance gate
        6. Log response to MLflow
        7. Return final response
        """
        
        _safe_mlflow_call("set_experiment", lambda: mlflow.set_experiment(Config.MLFLOW_EXPERIMENT_NAME))
        
        return _run_with_optional_mlflow("synthesize_response", lambda: self._synthesize_within_run(docs, user_query))

    def _synthesize_within_run(self, docs, user_query):
        # HINT: Handle case when no documents found
        if not docs:
            return "I couldn't find any relevant information to answer your question."
        
        # HINT: Build context from documents
        # Format: "- {content} (Source: {source})"
        context = "\n".join([
            f"- {doc.page_content} (Source: {doc.metadata.get('source', 'Unknown')})" 
            for doc in docs
        ])
        
        # HINT: Create prompt for LLM
        prompt = f"""
        You are a helpful travel assistant for Wanderlust Travels, an online travel agency.
        Use the following information from our knowledge base to answer the customer's question.
        
        Knowledge Base Information:
        {context}
        
        Customer Question: "{user_query}"
        
        Please provide a clear, helpful, and accurate answer based on the information above.
        If the information is not sufficient, let the customer know and provide general guidance.
        """  # HINT: context, user_query
        
        # HINT: Generate response using LLM
        try:
            response = self.llm.invoke(prompt)
        except Exception as exc:
            response = f"I couldn’t generate a response right now. Please try again. ({exc})"
        
        response_text = _coerce_text(response)
        
        # HINT: Validate output using governance gate
        gov_check = self.governance_gate.validate_output(response_text)
        
        if not gov_check['passed']:
            return "I generated a response but it didn't pass safety checks. Please rephrase your question."
        
        # HINT: Log response to MLflow as text file
        _safe_mlflow_call("log_text", lambda: mlflow.log_text(response, "final_response.txt"))
        
        return response