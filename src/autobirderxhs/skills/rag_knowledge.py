from typing import List, Dict, Any, Optional, Type
from pydantic import BaseModel, Field

from autobirderxhs.skills.base import Skill, registry
from autobirderxhs.rag.retriever import RAGRetriever


class RAGKnowledgeInput(BaseModel):
    query: str = Field(..., description="Query terms or species name (e.g. '小白鹭', '朱鹮' or '朱鹮习性') to search for in vector database")
    search_type: str = Field("similarity", description="Search strategy to use: 'similarity' (standard), 'mmr' (diverse), or 'multi_query' (enhanced)")
    limit: int = Field(4, description="Maximum number of context chunks or documents to retrieve")


class DocumentContext(BaseModel):
    content: str = Field(..., description="Raw text context from the referenced chunk")
    source: str = Field(..., description="Source path of the document chunk")
    file_name: str = Field(..., description="Name of the file containing the chunk information")
    chunk_index: int = Field(..., description="The segment chunk index from splitting")


class RAGKnowledgeOutput(BaseModel):
    query: str = Field(..., description="The query parameter executed")
    contexts: List[DocumentContext] = Field(default_factory=list, description="Structured lists of matching document chunks")
    formatted_context: str = Field(..., description="Plain-text formatted markdown context block compiled for direct LLM injection")


class RAGKnowledgeSkill(Skill):
    """
    RAG Bird Knowledge Skill.
    Interfaces directly with the local vector database to fetch bird knowledge and biological context.
    """
    def __init__(self):
        self.name = "rag_knowledge"
        self.description = (
            "Accesses local bird databases and expert knowledge bases, retrieving species details, "
            "conservation levels, visual traits, habitat coordinates, and behavioral characteristics."
        )
        self.input_schema = RAGKnowledgeInput
        self.output_schema = RAGKnowledgeOutput
        self.retriever = RAGRetriever()

    def execute(self, params: RAGKnowledgeInput) -> RAGKnowledgeOutput:
        # Resolve retriever logic
        docs = self.retriever.retrieve(
            query=params.query,
            limit=params.limit,
            search_type=params.search_type
        )
        
        # Compile document contexts
        contexts = []
        formatted_parts = []
        
        for i, doc in enumerate(docs):
            source_path = doc.metadata.get("source", "Unknown Source")
            file_name = doc.metadata.get("file_name", "Unknown File")
            chunk_index = doc.metadata.get("chunk_index", 0)
            
            contexts.append(
                DocumentContext(
                    content=doc.page_content,
                    source=source_path,
                    file_name=file_name,
                    chunk_index=chunk_index
                )
            )
            
            # Sub-sections formatting
            formatted_parts.append(
                f"--- [Doc Ref: {file_name} | Chunk: {chunk_index}] ---\n"
                f"{doc.page_content.strip()}"
            )
            
        formatted_context = "\n\n".join(formatted_parts) if formatted_parts else "No matching local knowledge context found."
        
        return RAGKnowledgeOutput(
            query=params.query,
            contexts=contexts,
            formatted_context=formatted_context
        )


# Instantiate and register
rag_knowledge_skill = RAGKnowledgeSkill()
registry.register(rag_knowledge_skill)
