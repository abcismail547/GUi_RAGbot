from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer
import numpy as np

# Initialize the Sentence Transformer model for embeddings
# 'all-MiniLM-L6-v2' is a good balance of size and performance for many tasks.
# You can choose other models from https://www.sbert.net/docs/pretrained_models.html
try:
    embedding_model = SentenceTransformer('all-MiniLM-L6-v2')
except Exception as e:
    print(f"Error loading SentenceTransformer model: {e}")
    print("Please ensure you have an internet connection to download the model.")
    embedding_model = None # Set to None if model loading fails

def split_text_into_chunks(text: str, chunk_size: int = 300, chunk_overlap: int = 200) -> list[str]:
    """
    Splits a given text into smaller, overlapping chunks.

    Args:
        text (str): The input text to be chunked.
        chunk_size (int): The maximum size of each chunk.
        chunk_overlap (int): The number of characters to overlap between chunks.

    Returns:
        list[str]: A list of text chunks.
    """
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
        is_separator_regex=False,
    )
    chunks = text_splitter.split_text(text)
    return chunks

def generate_embeddings(texts: list[str]) -> list[np.ndarray]:
    """
    Generates embeddings for a list of text chunks using the pre-loaded model.

    Args:
        texts (list[str]): A list of text chunks.

    Returns:
        list[np.ndarray]: A list of numpy arrays, where each array is an embedding for a chunk.
                          Returns an empty list if the embedding model failed to load.
    """
    if embedding_model is None:
        print("Embedding model not loaded. Cannot generate embeddings.")
        return []
    embeddings = embedding_model.encode(texts, convert_to_numpy=True)
    return embeddings.tolist() # Convert to list of lists for easier serialization/storage if needed later

if __name__ == '__main__':
    print("--- Testing Chunking and Embedding ---")
    sample_text = (
        "Large language models (LLMs) are advanced AI models capable of understanding and generating human-like text. "
        "They are trained on vast amounts of text data and can perform various natural language processing (NLP) tasks "
        "such as translation, summarization, and question answering. "
        "Retrieval-Augmented Generation (RAG) is a technique that combines the power of LLMs with information retrieval. "
        "In a RAG system, when a user asks a question, relevant documents or text snippets are first retrieved from a "
        "knowledge base. These retrieved snippets then serve as context for the LLM, allowing it to generate more "
        "accurate, up-to-date, and grounded responses, reducing the likelihood of hallucinations."
    )

    print(f"Original text length: {len(sample_text)} characters")

    # Test chunking
    chunks = split_text_into_chunks(sample_text, chunk_size=100, chunk_overlap=20)
    print(f"Number of chunks: {len(chunks)}")
    for i, chunk in enumerate(chunks):
        print(f"Chunk {i+1} (length {len(chunk)}): {chunk[:50]}...")

    # Test embedding generation
    if embedding_model:
        embeddings = generate_embeddings(chunks)
        print(f"Number of embeddings generated: {len(embeddings)}")
        if embeddings:
            print(f"Shape of first embedding: {np.array(embeddings[0]).shape}")
            print(f"First 10 dimensions of first embedding: {np.array(embeddings[0])[:10]}")
    else:
        print("Skipping embedding test because model failed to load.")
