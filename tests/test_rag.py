import os
import tempfile
from pathlib import Path
import pytest
from langchain_core.documents import Document

from autobirderxhs.config import settings
from autobirderxhs.rag.document_processor import DocumentProcessor
from autobirderxhs.rag.vectorstore import VectorStoreManager
from autobirderxhs.rag.retriever import RAGRetriever
from autobirderxhs.skills.base import registry, Skill
from autobirderxhs.skills.rag_knowledge import RAGKnowledgeInput, RAGKnowledgeSkill


def test_document_processor():
    """
    Test MD5 hash generation and document splitting logic.
    """
    processor = DocumentProcessor(chunk_size=100, chunk_overlap=20)
    
    with tempfile.NamedTemporaryFile(suffix=".txt", delete=False, mode="w", encoding="utf-8") as f:
        f.write("小白鹭是一种中型涉禽。身体纤瘦，全身羽毛白色。")
        temp_path = Path(f.name)

    try:
        # Check MD5 hash
        file_hash = processor.calculate_file_hash(temp_path)
        assert len(file_hash) == 32  # Standard MD5 length
        
        # Test document processing
        chunks = processor.process_document(temp_path)
        assert len(chunks) > 0
        
        # Ensure metadata is enriched
        chunk = chunks[0]
        assert chunk.metadata["file_name"] == temp_path.name
        assert chunk.metadata["file_hash"] == file_hash
        assert "chunk_hash" in chunk.metadata
        assert "char_count" in chunk.metadata
        assert chunk.metadata["chunk_index"] == 0
    finally:
        os.unlink(temp_path)


def test_vectorstore_and_retrieval():
    """
    Test Vector store document indexing and similarity retrieval.
    We test using Mock/Fake embeddings when OpenAI keys are absent, 
    ensuring code safety in local developer sandboxes.
    """
    import gc
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as temp_dir:
        # Override vector store persist dir to a temp directory
        manager = VectorStoreManager(persist_directory=Path(temp_dir))
        
        doc1_abs = str(Path("doc1.txt").resolve())
        doc2_abs = str(Path("doc2.txt").resolve())
        
        test_docs = [
            Document(
                page_content="小白鹭 (Little Egret) 在湿地觅食鱼虾。",
                metadata={"source": doc1_abs, "file_name": "doc1.txt", "chunk_index": 0, "chunk_hash": "hash_pt1"}
            ),
            Document(
                page_content="朱鹮 (Oriental Ibis) 是国家一级保护动物。",
                metadata={"source": doc2_abs, "file_name": "doc2.txt", "chunk_index": 0, "chunk_hash": "hash_pt2"}
            )
        ]
        
        # Test insertion
        success = manager.add_documents(test_docs, collection_name="test_collection")
        assert success is True
        
        # Set database and retreiver instances
        retriever = RAGRetriever(collection_name="test_collection")
        retriever._vectorstore = manager.get_vectorstore("test_collection")
        
        # Test basic similarity search
        results = retriever.retrieve("朱鹮", limit=1, search_type="similarity")
        assert len(results) == 1
        
        # Test deletion
        del_done = manager.delete_by_file(doc1_abs, collection_name="test_collection")
        assert del_done is True

        # Clean references and invoke GC to release Windows file locks
        del retriever
        del manager
        gc.collect()



def test_skill_registration_and_agent_tool_bridge():
    """
    Test that the Skill can be loaded from the registry and converted 
    properly into a LangChain Tool with matching args_schema.
    """
    # Verify RAG skill is present in default global registry
    rag_skill = registry.get("rag_knowledge")
    assert isinstance(rag_skill, RAGKnowledgeSkill)
    
    # Test converting to standard LangChain tool
    lc_tool = rag_skill.to_langchain_tool()
    
    assert lc_tool.name == "rag_knowledge"
    assert "bird" in lc_tool.description.lower() or "rag" in lc_tool.description.lower()
    
    # Verify Pydantic integration
    assert lc_tool.args_schema == RAGKnowledgeInput
