import faiss
import numpy as np
import os
import json

class FAISSVectorDatabase:
    """
    A simple FAISS-based vector database for storing and searching text embeddings.
    """
    def __init__(self, embedding_dimension: int = 384, db_path: str = "faiss_index.bin", texts_path: str = "faiss_texts.json"):
        """
        Initializes the FAISS index and loads existing data if available.

        Args:
            embedding_dimension (int): The dimension of the embeddings.
                                       (e.g., 'all-MiniLM-L6-v2' produces 384-dimensional embeddings)
            db_path (str): Path to save/load the FAISS index.
            texts_path (str): Path to save/load the corresponding text chunks.
        """
        self.embedding_dimension = embedding_dimension
        self.db_path = db_path
        self.texts_path = texts_path
        self.index = None
        self.texts = []
        self._load_index()

    def _load_index(self):
        """Loads the FAISS index and associated texts from disk."""
        if os.path.exists(self.db_path) and os.path.exists(self.texts_path):
            try:
                self.index = faiss.read_index(self.db_path)
                with open(self.texts_path, 'r', encoding='utf-8') as f:
                    self.texts = json.load(f)
                print(f"Loaded FAISS index with {len(self.texts)} vectors.")
            except Exception as e:
                print(f"Error loading FAISS index or texts: {e}. Starting with a new index.")
                self._initialize_new_index()
        else:
            self._initialize_new_index()

    def _initialize_new_index(self):
        """Initializes a new FAISS index."""
        # Using IndexFlatL2 for simple L2 distance similarity search
        self.index = faiss.IndexFlatL2(self.embedding_dimension)
        self.texts = []
        print("Initialized new FAISS index.")

    def add_documents(self, embeddings: list[np.ndarray], texts: list[str]):
        """
        Adds a batch of embeddings and their corresponding text chunks to the database.

        Args:
            embeddings (list[np.ndarray]): A list of embeddings (numpy arrays).
            texts (list[str]): A list of text chunks corresponding to the embeddings.
        """
        if not embeddings or not texts:
            print("No embeddings or texts provided to add.")
            return

        if len(embeddings) != len(texts):
            raise ValueError("Number of embeddings must match the number of texts.")

        # Ensure embeddings are numpy arrays and float32
        embeddings_np = np.array(embeddings).astype('float32')

        if self.index.is_trained: # Check if the index is trained (IndexFlatL2 is always trained)
            self.index.add(embeddings_np)
            self.texts.extend(texts)
            self._save_index() # Save after adding
            print(f"Added {len(embeddings)} documents. Total documents: {len(self.texts)}")
        else:
            print("FAISS index is not trained. Cannot add documents.")


    def search(self, query_embedding: np.ndarray, k: int = 5) -> list[str]:
        """
        Searches the database for the top-k most similar text chunks to the query embedding.

        Args:
            query_embedding (np.ndarray): The embedding of the query.
            k (int): The number of top similar results to retrieve.

        Returns:
            list[str]: A list of the most relevant text chunks.
        """
        if self.index.ntotal == 0:
            print("Database is empty. No documents to search.")
            return []

        # Ensure query embedding is a numpy array and float32, and reshaped for FAISS
        query_embedding_np = np.array(query_embedding).astype('float32').reshape(1, -1)

        # D: distances, I: indices
        distances, indices = self.index.search(query_embedding_np, k)

        retrieved_texts = []
        for i in indices[0]:
            if i != -1 and i < len(self.texts): # Check for valid index
                retrieved_texts.append(self.texts[i])
        return retrieved_texts

    def _save_index(self):
        """Saves the FAISS index and associated texts to disk."""
        try:
            faiss.write_index(self.index, self.db_path)
            with open(self.texts_path, 'w', encoding='utf-8') as f:
                json.dump(self.texts, f, ensure_ascii=False, indent=4)
            print(f"FAISS index and texts saved to {self.db_path} and {self.texts_path}")
        except Exception as e:
            print(f"Error saving FAISS index or texts: {e}")

    def clear_database(self):
        """Clears all documents from the database."""
        self._initialize_new_index()
        self._save_index()
        print("FAISS database cleared.")

if __name__ == '__main__':
    print("--- Testing FAISSVectorDatabase ---")

    # Dummy embeddings and texts for testing
    test_texts = [
        "The quick brown fox jumps over the lazy dog.",
        "A fast animal, the fox, leaps over a sleepy canine.",
        "Cats love to chase mice.",
        "Dogs are loyal companions.",
        "Artificial intelligence is transforming the world.",
        "Machine learning is a subset of AI."
    ]

    # Generate dummy embeddings (in a real scenario, use chunking.py)
    # Ensure chunking.py's embedding_model is loaded or mock it
    from chunking import generate_embeddings, embedding_model
    if embedding_model is None:
        print("Cannot run full FAISS test as embedding model is not loaded.")
        exit()

    test_embeddings = generate_embeddings(test_texts)

    if not test_embeddings:
        print("No embeddings generated, skipping FAISS test.")
        exit()

    # Initialize and add documents
    db = FAISSVectorDatabase(embedding_dimension=np.array(test_embeddings[0]).shape[0],
                             db_path="test_faiss_index.bin",
                             texts_path="test_faiss_texts.json")
    db.add_documents(test_embeddings, test_texts)

    # Test search
    query_text = "What about quick brown animals?"
    query_embedding = generate_embeddings([query_text])[0] # Get embedding for query

    print(f"\nSearching for: '{query_text}'")
    results = db.search(query_embedding, k=2)
    print("Top 2 relevant texts:")
    for i, text in enumerate(results):
        print(f"{i+1}. {text}")

    query_text_ai = "Tell me about AI."
    query_embedding_ai = generate_embeddings([query_text_ai])[0]

    print(f"\nSearching for: '{query_text_ai}'")
    results_ai = db.search(query_embedding_ai, k=2)
    print("Top 2 relevant texts:")
    for i, text in enumerate(results_ai):
        print(f"{i+1}. {text}")

    # Clear the database for next run
    db.clear_database()
    # Clean up test files
    if os.path.exists("test_faiss_index.bin"):
        os.remove("test_faiss_index.bin")
    if os.path.exists("test_faiss_texts.json"):
        os.remove("test_faiss_texts.json")
