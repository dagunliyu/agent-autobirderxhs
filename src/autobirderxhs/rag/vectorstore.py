import shutil
from pathlib import Path
from typing import List, Optional
from langchain_chroma import Chroma
from langchain_core.documents import Document
from loguru import logger

from autobirderxhs.config import settings
from autobirderxhs.rag.embeddings import EmbeddingManager


class VectorStoreManager:
    """
    Manages vector database (ChromaDB) connection, collections, 
    document insertions, deletions, and updates.
    """

    def __init__(self, persist_directory: Optional[Path] = None):
        self.persist_directory = persist_directory or settings.vectorstore_dir
        self.embeddings = EmbeddingManager.get_embeddings()

    def get_vectorstore(self, collection_name: str = "bird_knowledge") -> Chroma:
        """
        Creates or loads a persistent Chroma vector store collection.
        """
        return Chroma(
            collection_name=collection_name,
            embedding_function=self.embeddings,
            persist_directory=str(self.persist_directory.resolve())
        )

    def add_documents(self, documents: List[Document], collection_name: str = "bird_knowledge") -> bool:
        """
        Splits and inserts documents into the database securely.
        Uses deterministic 'chunk_hash' as vector IDs to prevent duplicate inserts and allow clean upgrades.
        """
        if not documents:
            logger.warning("No documents provided to add_documents.")
            return False

        vectorstore = self.get_vectorstore(collection_name)
        
        # Extract or generate unique IDs for each chunk.
        # This keeps database free of duplicate entries when files are re-scanned.
        ids = []
        for doc in documents:
            chunk_hash = doc.metadata.get("chunk_hash")
            if chunk_hash:
                ids.append(chunk_hash)
            else:
                # Fallback to standard deterministic hash based on content if not present
                import hashlib
                unique_str = f"{collection_name}_{doc.page_content}"
                ids.append(hashlib.sha256(unique_str.encode()).hexdigest())

        try:
            logger.info(f"Adding {len(documents)} document chunks to Collection '{collection_name}'...")
            vectorstore.add_documents(documents=documents, ids=ids)
            logger.info("Successfully added documents.")
            return True
        except Exception as e:
            logger.error(f"Failed to add documents to ChromaDB: {e}")
            return False

    def delete_by_file(self, file_path: str, collection_name: str = "bird_knowledge") -> bool:
        """
        Deletes all chunks indexed from a specific source file.
        Useful when a file gets modified or deleted.
        """
        vectorstore = self.get_vectorstore(collection_name)
        normalized_path = str(Path(file_path).resolve())
        
        try:
            # Under the hood, LangChain Chroma can search or delete using metadata filters
            # However, direct delete with filter depends on Chroma client version.
            # A bulletproof way in LangChain Chroma is finding the ids first or utilizando get()
            collection = vectorstore._collection
            results = collection.get(where={"source": normalized_path})
            ids_to_delete = results.get("ids", [])
            
            if ids_to_delete:
                logger.info(f"Deleting {len(ids_to_delete)} existing chunks for file: {file_path}")
                vectorstore.delete(ids=ids_to_delete)
                return True
            else:
                logger.debug(f"No existing chunks found under 'source' filter: {normalized_path}")
                return False
        except Exception as e:
            logger.error(f"Failed to delete chunks by file source: {e}")
            return False

    def clear_collection(self, collection_name: str = "bird_knowledge") -> bool:
        """
        Resetting and deleting the entire directory to ensure clean wipe of the collection.
        """
        logger.warning(f"Resetting Collection '{collection_name}'...!")
        try:
            shutil.rmtree(self.persist_directory)
            self.persist_directory.mkdir(parents=True, exist_ok=True)
            logger.info("Collection cleared and initialized successfully.")
            return True
        except Exception as e:
            logger.error(f"Resetting vector store path failed: {e}")
            return False
