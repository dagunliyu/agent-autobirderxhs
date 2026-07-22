import hashlib
from pathlib import Path
from typing import List, Dict, Any, Optional
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from loguru import logger


class DocumentProcessor:
    """
    Handles loading, parsing, splitting, metadata enrichment, 
    and document integrity checks (e.g., checksum-based incremental updates).
    """

    def __init__(
        self,
        chunk_size: int = 1000,
        chunk_overlap: int = 200
    ):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            length_function=len,
            separators=["\n\n", "\n", "。", "！", "？", " ", ""]
        )

    @staticmethod
    def calculate_file_hash(file_path: Path) -> str:
        """
        Calculate MD5 checksum of a file to check for changes since last indexing.
        """
        hasher = hashlib.md5()
        with open(file_path, "rb") as f:
            for chunk in iter(lambda: f.read(4096), b""):
                hasher.update(chunk)
        return hasher.hexdigest()

    def load_document(self, file_path: Path) -> List[Document]:
        """
        Load a file as standard LangChain Documents depending on its suffix.
        Handles .md, .txt, and is easily extendable for .pdf / .docx.
        """
        if not file_path.exists():
            logger.error(f"File not found: {file_path}")
            return []

        suffix = file_path.suffix.lower()
        content = ""
        metadata: Dict[str, Any] = {
            "source": str(file_path.resolve()),
            "file_name": file_path.name,
            "file_hash": self.calculate_file_hash(file_path)
        }

        try:
            if suffix in [".txt", ".md"]:
                with open(file_path, "r", encoding="utf-8") as f:
                    content = f.read()
            elif suffix == ".pdf":
                # Fallback handler or standard pypdf loader if imported
                try:
                    from langchain_community.document_loaders import PyPDFLoader
                    loader = PyPDFLoader(str(file_path))
                    docs = loader.load()
                    # Keep original file_hash and metadata from loader
                    for d in docs:
                        d.metadata.update(metadata)
                    return docs
                except ImportError:
                    logger.warning("pypdf or langchain-community is not fully configured, importing PDF as binary text fallback.")
                    with open(file_path, "r", errors="ignore", encoding="utf-8") as f:
                        content = f.read()
            else:
                # Other files loaded as raw text with standard encoding fallback
                with open(file_path, "r", errors="ignore", encoding="utf-8") as f:
                    content = f.read()
        except Exception as e:
            logger.error(f"Error reading file {file_path}: {e}")
            return []

        return [Document(page_content=content, metadata=metadata)]

    def process_document(self, file_path: Path) -> List[Document]:
        """
        Load, split, and enrich metadata for a file.
        """
        logger.info(f"Processing document: {file_path.name}")
        raw_docs = self.load_document(file_path)
        if not raw_docs:
            return []

        # Split documents
        split_docs = self.text_splitter.split_documents(raw_docs)

        # Enrich metadata
        enriched_docs = []
        for index, doc in enumerate(split_docs):
            doc.metadata["chunk_index"] = index
            doc.metadata["char_count"] = len(doc.page_content)
            
            # Create a unique chunk hash based on source, page_content, and index
            unique_str = f"{doc.metadata.get('source', '')}_{index}_{doc.page_content}"
            doc.metadata["chunk_hash"] = hashlib.sha256(unique_str.encode()).hexdigest()
            enriched_docs.append(doc)

        logger.info(f"Successfully split {file_path.name} into {len(enriched_docs)} chunks.")
        return enriched_docs
