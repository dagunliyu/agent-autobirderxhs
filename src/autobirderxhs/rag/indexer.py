import json
import os
import sys
from pathlib import Path
from typing import Dict, Any, Set
from datetime import datetime
from loguru import logger

from autobirderxhs.config import settings
from autobirderxhs.rag.document_processor import DocumentProcessor
from autobirderxhs.rag.vectorstore import VectorStoreManager


class RAGIndexer:
    """
    RAG Database Indexer.
    Scans specified directories, tracks file hashes for incremental updates, 
    and handles automatic purging of deleted files.
    """

    def __init__(self):
        self.doc_processor = DocumentProcessor()
        self.vector_manager = VectorStoreManager()
        self.state_file_path = settings.vectorstore_dir / "index_state.json"
        self.collection_name = "bird_knowledge"

    def load_index_state(self) -> Dict[str, Dict[str, Any]]:
        """
        Loads the indexing state (hashes, modification dates) from JSON file.
        """
        if not self.state_file_path.exists():
            return {}
        try:
            with open(self.state_file_path, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception as e:
            logger.error(f"Failed to load index state state file: {e}")
            return {}

    def save_index_state(self, state: Dict[str, Dict[str, Any]]):
        """
        Saves the current indexing state to JSON file.
        """
        try:
            self.state_file_path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.state_file_path, "w", encoding="utf-8") as f:
                json.dump(state, f, indent=4, ensure_ascii=False)
            logger.debug("Successfully saved RAG index state.")
        except Exception as e:
            logger.error(f"Failed to save index state: {e}")

    def run_indexing(self, force_rebuild: bool = False) -> Dict[str, Any]:
        """
        Main execution flow to index files in settings.knowledge_dir.
        Compares with index_state.json to execute incremental updates or removals.
        """
        knowledge_dir = settings.knowledge_dir
        if not knowledge_dir.exists():
            logger.warning(f"Knowledge directory {knowledge_dir} does not exist, creating empty directory.")
            knowledge_dir.mkdir(parents=True, exist_ok=True)
            return {"indexed": 0, "deleted": 0, "status": "empty"}

        if force_rebuild:
            logger.warning("Force rebuild requested. Purging existing vector index...")
            self.vector_manager.clear_collection(self.collection_name)
            state = {}
        else:
            state = self.load_index_state()

        # Find all files in knowledge directory recursively
        supported_extensions = {".txt", ".md", ".pdf"}
        all_files: Set[Path] = set()
        for ext in supported_extensions:
            all_files.update(knowledge_dir.rglob(f"*{ext}"))
            all_files.update(knowledge_dir.rglob(f"*{ext.upper()}"))

        logger.info(f"Discovered {len(all_files)} matching files in {knowledge_dir}")

        indexed_count = 0
        deleted_count = 0
        current_paths: Set[str] = set()

        for file_path in all_files:
            # We store relative path as the lookup key to maintain OS independence
            rel_path = str(file_path.relative_to(knowledge_dir))
            current_paths.add(rel_path)
            
            file_hash = self.doc_processor.calculate_file_hash(file_path)
            
            # Check if file has changed
            existing_entry = state.get(rel_path)
            if existing_entry and existing_entry.get("file_hash") == file_hash:
                logger.debug(f"Skipping unchanged file: {rel_path}")
                continue

            logger.info(f"Indexing new or modified file: {rel_path}")
            
            # If modified (hash mismatch), delete old db vectors first
            if existing_entry:
                self.vector_manager.delete_by_file(str(file_path.resolve()), self.collection_name)
                deleted_count += 1
            
            # Process and index file chunks
            chunks = self.doc_processor.process_document(file_path)
            if chunks:
                success = self.vector_manager.add_documents(chunks, self.collection_name)
                if success:
                    # Update indexing metadata
                    state[rel_path] = {
                        "file_hash": file_hash,
                        "relative_path": rel_path,
                        "absolute_path": str(file_path.resolve()),
                        "last_indexed": datetime.now().isoformat(),
                        "chunk_count": len(chunks)
                    }
                    indexed_count += 1

        # Locate and purge deleted files
        recorded_paths = set(state.keys())
        deleted_paths = recorded_paths - current_paths
        for rel_path in deleted_paths:
            entry = state[rel_path]
            abs_path = entry.get("absolute_path")
            logger.info(f"Purging deleted document from index: {rel_path}")
            if abs_path:
                self.vector_manager.delete_by_file(abs_path, self.collection_name)
            del state[rel_path]
            deleted_count += 1

        if indexed_count > 0 or deleted_count > 0:
            self.save_index_state(state)
            logger.info(f"Indexing completed: {indexed_count} files added/updated, {deleted_count} deleted.")
        else:
            logger.info("No changes found. Database is completely up to date.")

        return {
            "indexed": indexed_count,
            "deleted": deleted_count,
            "total_files": len(state)
        }


def main():
    """
    Command Line Interface entry-point.
    """
    logger.add(sys.stdout, format="<green>{time:YYYY-MM-DD HH:mm:ss}</green> | <level>{level: <8}</level> | {message}", level="INFO")
    logger.info("Starting RAG Indexer...")
    
    force = "--force" in sys.argv or "-f" in sys.argv
    indexer = RAGIndexer()
    results = indexer.run_indexing(force_rebuild=force)
    
    print("\n================ Index Summary ================")
    print(f"Status:   OK")
    print(f"Indexed:  {results['indexed']} files")
    print(f"Pruned:   {results['deleted']} files")
    print(f"Total:    {results['total_files']} files active")
    print("===============================================")


if __name__ == "__main__":
    main()
