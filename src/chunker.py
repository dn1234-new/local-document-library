"""Step 2: split loaded documents into overlapping chunks with metadata."""
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

DEFAULT_CHUNK_SIZE = 800     # characters per chunk
DEFAULT_CHUNK_OVERLAP = 100  # characters shared between neighbouring chunks


def chunk_documents(
    docs: list[Document],
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> list[Document]:
    """Split documents at natural boundaries (paragraph, line, sentence, word).

    Each chunk keeps the metadata of its source page and gets:
      chunk_id     unique id, e.g. "guide.pdf:p3:c2"
      chunk_index  position of the chunk within its page
      chunk_chars  length of the chunk text
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
        length_function=len,
    )

    chunks: list[Document] = []
    for doc in docs:
        pieces = splitter.split_documents([doc])
        source = doc.metadata.get("source_file", "unknown")
        page = doc.metadata.get("page", "na")
        for i, piece in enumerate(pieces):
            piece.metadata = {
                **doc.metadata,
                "chunk_id": f"{source}:p{page}:c{i}",
                "chunk_index": i,
                "chunk_chars": len(piece.page_content),
            }
            chunks.append(piece)
    return chunks
