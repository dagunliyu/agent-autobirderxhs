import os
import hashlib
from typing import List, Dict, Any, Optional
from langchain_core.documents import Document
from langchain_openai import ChatOpenAI
from langchain_chroma import Chroma
from loguru import logger

from autobirderxhs.config import settings
from autobirderxhs.rag.vectorstore import VectorStoreManager


class RAGRetriever:
    """
    RAG Search and Retrieval System.
    Supports Similarity Search, Maximal Marginal Relevance (MMR), 
    and LLM-driven Multi-Query Expansion.
    """

    def __init__(self, collection_name: str = "bird_knowledge"):
        self.vector_manager = VectorStoreManager()
        self.collection_name = collection_name
        self._vectorstore: Optional[Chroma] = None

    @property
    def vectorstore(self) -> Chroma:
        """
        Lazily initialize and return the Chroma vector store.
        """
        if self._vectorstore is None:
            self._vectorstore = self.vector_manager.get_vectorstore(self.collection_name)
        return self._vectorstore

    def retrieve(
        self,
        query: str,
        limit: int = 4,
        search_type: str = "similarity"
    ) -> List[Document]:
        """
        Main retrieval method. Supports:
        - "similarity": standard cosine similarity.
        - "mmr": Maximal Marginal Relevance (diverse retrieval).
        - "multi_query": Generates alternate queries via LLM to retrieve richer, more robust context.
        """
        logger.info(f"Retrieving context for query: '{query}' via search_type='{search_type}'")
        
        if search_type == "similarity":
            return self.vectorstore.similarity_search(query, k=limit)
            
        elif search_type == "mmr":
            # fetch_k is the pool to choose from; we filter it down to 'limit' target documents
            return self.vectorstore.max_marginal_relevance_search(
                query, 
                k=limit, 
                fetch_k=max(20, limit * 3)
            )
            
        elif search_type == "multi_query":
            return self.retrieve_multi_query(query, limit=limit)
            
        else:
            logger.warning(f"Unknown search_type '{search_type}', defaulting to 'similarity'.")
            return self.vectorstore.similarity_search(query, k=limit)

    def retrieve_multi_query(self, query: str, limit: int = 4) -> List[Document]:
        """
        Uses an LLM to generate alternative phrasing/sub-queries of the user's prompt.
        Retrieved docs from all query variants are combined and deduplicated.
        """
        # 1. Fallback to standard similarity search if neither local GGUF nor OpenAI API key is available
        if not settings.local_gguf_path and not settings.openai_api_key:
            # We also check os.environ locally just in case it wasn't captured by Settings
            if os.environ.get("LOCAL_GGUF_PATH"):
                settings.local_gguf_path = os.environ.get("LOCAL_GGUF_PATH")
            else:
                logger.warning("Local GGUF path and OpenAI API key missing. Skipping Multi-Query expansion, running similarity search.")
                return self.vectorstore.similarity_search(query, k=limit)

        try:
            # 2. Local Llama-CPP Model initialization
            if settings.local_gguf_path:
                logger.info(f"Loading local GGUF model for multi-query from: {settings.local_gguf_path}")
                from langchain_community.chat_models import ChatLlamaCpp
                llm = ChatLlamaCpp(
                    model_path=settings.local_gguf_path,
                    temperature=0.1,
                    n_ctx=2048,
                    max_tokens=256,
                    verbose=False # Set to True to see cpp logs
                )
            # 3. Default to OpenAI API
            else:
                llm = ChatOpenAI(
                    api_key=settings.openai_api_key,
                    base_url=settings.openai_api_base,
                    model_name=settings.llm_model,
                    temperature=0.1
                )
            
            # Generate 3 alternative questions
            system_prompt = (
                "You are an AI assistant helping query a local domain knowledge base.\n"
                "Your task is to generate three alternative versions of the user query to solve potential "
                "vocabulary mismatch or synonym matching. Generate each alternative on a new line.\n"
                "Do NOT output numbers, prefixes, explanation, or XML tags. Just the queries, one per line."
            )
            
            logger.info("Requesting Multi-Query expansions from LLM...")
            response = llm.invoke([
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": f"Query: {query}"}
            ])
            
            # Split lines and filter out empty query variants
            queries = [q.strip() for q in response.content.strip().split("\n") if q.strip()]
            logger.info(f"Generated alternative queries: {queries}")
            
            # Combine original query with generated ones
            all_target_queries = [query] + queries[:3]
            
            aggregated_docs: Dict[str, Document] = {}
            for q in all_target_queries:
                results = self.vectorstore.similarity_search(q, k=limit)
                for doc in results:
                    # Deduplicate using distinct chunk hashes
                    chunk_hash = doc.metadata.get("chunk_hash")
                    if not chunk_hash:
                        chunk_hash = hashlib.sha256((doc.page_content).encode()).hexdigest()
                    
                    if chunk_hash not in aggregated_docs:
                        aggregated_docs[chunk_hash] = doc
            
            # Convert map back to list. To stay concise, return the top 'limit' entries.
            # In a highly advanced RAG system, we could re-rank them, but deduplication does 90% of the job!
            final_docs = list(aggregated_docs.values())[:limit]
            logger.info(f"Multi-Query retrieved {len(final_docs)} unique contexts.")
            return final_docs
            
        except Exception as e:
            logger.error(f"Failed to generate or retrieve multi-query variants: {e}")
            logger.info("Falling back to standard similarity search.")
            return self.vectorstore.similarity_search(query, k=limit)
