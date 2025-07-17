import sys
import os
from PyQt5.QtWidgets import (
    QApplication, QWidget, QVBoxLayout, QHBoxLayout, QPushButton,
    QTextEdit, QLineEdit, QListWidget, QFileDialog, QLabel, QProgressBar, 
    QMessageBox, QComboBox, QInputDialog
)
from PyQt5.QtCore import Qt, QThread, pyqtSignal
from PyQt5.QtGui import QFont, QColor, QTextCharFormat, QTextCursor

# Import our custom modules
from extractor import extract_text
from chunking import split_text_into_chunks, generate_embeddings, embedding_model
from ui_component.dialogs import show_red_warning
from vector_database import FAISSVectorDatabase
from llm import get_llm_response, create_rag_prompt
from ui_component.chatbubble import get_chat_bubble_html
import google.generativeai as genai


# Constants
EMBEDDING_DIMENSION = 384 # Dimension for 'all-MiniLM-L6-v2'
FAISS_DB_PATH = "rag_faiss_index.bin"
FAISS_TEXTS_PATH = "rag_faiss_texts.json"
DEFAULT_LLM_MODEL = "gemma3"  # Default model

class RAGApp(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("RAG-bot")
        self.setGeometry(100, 100, 1000, 700) # Increased window size

        self.faiss_db = None
        self.worker_thread = None
        self.current_model = DEFAULT_LLM_MODEL
        self.google_api_key = None  # Will be set if using Gemini

        self.init_ui()
        self.init_faiss_db()

    def init_faiss_db(self):
        """Initializes the FAISS database."""
        if embedding_model is None:
            QMessageBox.critical(self, "Error", "Embedding model failed to load. Please check your internet connection and restart the application.")
            return

        try:
            # Initialize FAISS DB with the correct embedding dimension
            self.faiss_db = FAISSVectorDatabase(
                embedding_dimension=EMBEDDING_DIMENSION,
                db_path=FAISS_DB_PATH,
                texts_path=FAISS_TEXTS_PATH
            )
            # Check if the database loaded any documents
            if self.faiss_db.index.ntotal > 0:
                self.add_message(f"Loaded {self.faiss_db.index.ntotal} documents from previous session.", "system")
                # Populate the document list if documents were loaded
                for i, text_chunk in enumerate(self.faiss_db.texts):
                    # For simplicity, we just add a generic "Document Chunk X"
                    # In a real app, you might store original file names or document IDs
                    if i % 100 == 0: # Avoid adding too many items to list widget
                        self.document_list.addItem(f"Document Chunk {i+1}...")
            else:
                self.add_message("FAISS database initialized. Ready to upload documents.", "system")
        except Exception as e:
            QMessageBox.critical(self, "Database Error", f"Failed to initialize FAISS database: {e}")
            self.faiss_db = None # Ensure it's None if initialization fails

    def init_ui(self):
        """Sets up the main GUI layout and widgets."""
        main_layout = QHBoxLayout()

        # Left Panel: Document Management (keep this exactly the same)
        left_panel = QVBoxLayout()
        left_panel.setAlignment(Qt.AlignTop)
        left_panel.setSpacing(15)

        # Document Upload Section
        doc_upload_label = QLabel("Upload Documents:")
        doc_upload_label.setFont(QFont("Arial", 12, QFont.Bold))
        left_panel.addWidget(doc_upload_label)

        self.upload_button = QPushButton("Upload PDF/TXT/Image")
        self.upload_button.setFont(QFont("Arial", 10))
        self.upload_button.clicked.connect(self.upload_document)
        left_panel.addWidget(self.upload_button)

        self.clear_db_button = QPushButton("Clear All Documents")
        self.clear_db_button.setFont(QFont("Arial", 10))
        self.clear_db_button.setStyleSheet("background-color: #f44336; color: white;")
        self.clear_db_button.clicked.connect(self.clear_database_prompt)
        left_panel.addWidget(self.clear_db_button)

        # Uploaded Documents List
        uploaded_docs_label = QLabel("Uploaded Documents:")
        uploaded_docs_label.setFont(QFont("Arial", 12, QFont.Bold))
        left_panel.addWidget(uploaded_docs_label)

        self.document_list = QListWidget()
        self.document_list.setFont(QFont("Arial", 10))
        left_panel.addWidget(self.document_list)

        main_layout.addLayout(left_panel, 1) # Left panel takes 1/3 of width

        # Right Panel: Chat Interface
        right_panel = QVBoxLayout()
        right_panel.setSpacing(10)

        # Chat Display Area
        self.chat_display = QTextEdit()
        self.chat_display.setReadOnly(True)
        self.chat_display.setFont(QFont("Arial", 10))
        self.chat_display.setStyleSheet("background-color: #f0f2f5; border-radius: 8px; padding: 10px;")
        right_panel.addWidget(self.chat_display)

        # Progress Bar
        self.progress_bar = QProgressBar()
        self.progress_bar.setAlignment(Qt.AlignCenter)
        self.progress_bar.setTextVisible(True)
        self.progress_bar.setFormat("Idle")
        self.progress_bar.setVisible(False) # Hidden by default
        right_panel.addWidget(self.progress_bar)

        # Model Selection Dropdown
        model_layout = QHBoxLayout()
        model_label = QLabel("LLM Model:")
        model_label.setFont(QFont("Arial", 10))
        model_layout.addWidget(model_label)
        
        self.model_dropdown = QComboBox()
        self.model_dropdown.addItem("Gemma 3 (Local)", "gemma3")
        self.model_dropdown.addItem("gemini-2.5-flash (Google)", "gemini-2.5-flash")
        self.model_dropdown.setCurrentIndex(0)  # Default to Gemma3
        self.model_dropdown.currentIndexChanged.connect(self.on_model_changed)
        model_layout.addWidget(self.model_dropdown)
        
        right_panel.addLayout(model_layout)

        # User Input Area
        input_layout = QHBoxLayout()
        self.user_input = QLineEdit()
        self.user_input.setPlaceholderText("Ask Rag-bot...")
        self.user_input.setFont(QFont("Arial", 10))
        self.user_input.setMinimumHeight(100)  # Increased height
        self.user_input.returnPressed.connect(self.send_message)
        input_layout.addWidget(self.user_input)

        self.send_button = QPushButton("Send")
        self.send_button.setFont(QFont("Arial", 10, QFont.Bold))
        self.send_button.setStyleSheet("background-color: #4CAF50; color: white; border-radius: 5px; padding: 8px 15px;")
        self.send_button.clicked.connect(self.send_message)
        input_layout.addWidget(self.send_button)

        right_panel.addLayout(input_layout)

        main_layout.addLayout(right_panel, 3) # Right panel takes 3/4 of width

        self.setLayout(main_layout)

        # Initial welcome message
        self.add_message("Welcome to your RAG Chat App! Upload documents to start chatting.", "system")

    def on_model_changed(self, index):
        """Handles model selection change."""
        self.current_model = self.model_dropdown.currentData()
        if self.current_model == "gemini-2.5-flash" and not self.google_api_key:
            api_key, ok = QInputDialog.getText(self, 'Google API Key', 
                                            'Enter your Google GenAI API key:',
                                            QLineEdit.Normal)
            if ok and api_key:
                self.google_api_key = api_key
                self.add_message("Google Gemini model selected. API key saved.", "system")
            else:
                self.model_dropdown.setCurrentIndex(0)  # Revert to Gemma3
                self.current_model = "gemma3"
                self.add_message("Google Gemini requires an API key. Reverted to Gemma3.", "system")
        else:
            self.add_message(f"Switched to {self.model_dropdown.currentText()} model.", "system")

    def add_message(self, message: str, sender: str):
        """
        Adds a chat bubble to the chat_display using HTML.

        Args:
            message (str): The message content.
            sender (str): 'user', 'llm', or 'system'.
        """
        # Color based on sender
        if sender == "user":
            color = "#f0f2f5"  # Blue
        elif sender == "llm":
            color = "#f0f2f5"  # Light Gray
        else:
            color = "#f0f2f5"  # System message color, though not used directly

        # Generate HTML bubble
        bubble_html = get_chat_bubble_html(message, color, sender)

        # Append to stored HTML and update QTextEdit
        if not hasattr(self, "chat_html"):
            self.chat_html = ""

        self.chat_html += bubble_html
        self.chat_display.setHtml(self.chat_html)
        self.chat_display.verticalScrollBar().setValue(
            self.chat_display.verticalScrollBar().maximum()
        )



    def upload_document(self):
        """Opens a file dialog for document selection and starts processing."""
        if self.worker_thread and self.worker_thread.isRunning():
            show_red_warning(self, "Busy", "Please wait for the current operation to finish.")
            return

        # Filter for common document types
        file_dialog = QFileDialog(self)
        file_dialog.setNameFilter("Documents (*.pdf *.txt *.png *.jpg *.jpeg)")
        file_dialog.setFileMode(QFileDialog.ExistingFile)

        if file_dialog.exec_():
            file_path = file_dialog.selectedFiles()[0]
            self.add_message(f"Uploading and processing: {os.path.basename(file_path)}...", "system")
            self.set_ui_busy(True, "Processing Document...")

            self.worker_thread = WorkerThread("extract_and_process",
                                              {'file_path': file_path, 'faiss_db_instance': self.faiss_db})
            self.worker_thread.finished.connect(self.on_document_processed)
            self.worker_thread.error.connect(self.on_worker_error)
            self.worker_thread.progress.connect(self.update_progress)
            self.worker_thread.start()

    def on_document_processed(self, task_type, result):
        """Callback when document processing is finished."""
        self.set_ui_busy(False)
        if task_type == "extract_and_process":
            self.add_message(f"Successfully processed and added '{result}' to the knowledge base.", "system")
            self.document_list.addItem(result)


    def send_message(self):
        """Sends the user's message to the RAG system."""
        user_query = self.user_input.text().strip()
        if not user_query:
            return

        if self.worker_thread and self.worker_thread.isRunning():
            show_red_warning(self, "Busy", "Please wait for the current operation to finish.")
            return

        if self.faiss_db is None or self.faiss_db.index.ntotal == 0:
            show_red_warning(self, "No Documents", "Please upload documents before asking questions.")
            return

        self.add_message(user_query, "user")
        self.user_input.clear()
        self.set_ui_busy(True, "Generating response...")

        self.worker_thread = WorkerThread("chat_query", {
            'query': user_query, 
            'faiss_db_instance': self.faiss_db,
            'model': self.current_model,
            'google_genai_api_key': self.google_api_key
        })
        self.worker_thread.finished.connect(self.on_llm_response)
        self.worker_thread.error.connect(self.on_worker_error)
        self.worker_thread.progress.connect(self.update_progress)
        self.worker_thread.start()

    def on_llm_response(self, task_type, response):
        """Callback when LLM response is received."""
        self.set_ui_busy(False)
        if task_type == "chat_query":
            self.add_message(response, "llm")

    def on_worker_error(self, task_type, error_message):
        """Callback for errors from worker thread."""
        self.set_ui_busy(False)
        QMessageBox.critical(self, f"Operation Error ({task_type})", error_message)
        self.add_message(f"Error during {task_type}: {error_message}", "system")

    def update_progress(self, task_type, percentage):
        """Updates the progress bar."""
        self.progress_bar.setValue(percentage)
        self.progress_bar.setFormat(f"{task_type.replace('_', ' ').title()}... {percentage}%")

    def set_ui_busy(self, busy: bool, message: str = ""):
        """Enables/disables UI elements and shows/hides progress bar."""
        self.upload_button.setEnabled(not busy)
        self.clear_db_button.setEnabled(not busy)
        self.user_input.setEnabled(not busy)
        self.send_button.setEnabled(not busy)
        self.progress_bar.setVisible(busy)
        if busy:
            self.progress_bar.setValue(0)
            self.progress_bar.setFormat(message)
        else:
            self.progress_bar.setValue(0)
            self.progress_bar.setFormat("Idle")

    def clear_database_prompt(self):
        """Prompts the user before clearing the database."""
        reply = QMessageBox.question(self, 'Clear Database',
                                     "Are you sure you want to clear all uploaded documents from the knowledge base? This action cannot be undone.",
                                     QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
        if reply == QMessageBox.Yes:
            self.clear_database()

    def clear_database(self):
        """Clears the FAISS database and updates the UI."""
        if self.faiss_db:
            self.faiss_db.clear_database()
            self.document_list.clear()
            self.add_message("All documents cleared from the knowledge base.", "system")
        else:
            # Show red warning dialog instead of just adding a message
            show_red_warning(self, "Database Error", "Database not initialized.")
            self.add_message("Database not initialized.", "system")  # Optional: keep this if you still want the message in your chat


class WorkerThread(QThread):
    finished = pyqtSignal(str, object) # Signal to emit when task is done: (task_type, result)
    error = pyqtSignal(str, str)     # Signal for errors: (task_type, error_message)
    progress = pyqtSignal(str, int)  # Signal for progress updates: (task_type, percentage)

    def __init__(self, task_type: str, data: dict = None):
        super().__init__()
        self.task_type = task_type
        self.data = data

    def run(self):
        try:
            if self.task_type == "extract_and_process":
                file_path = self.data['file_path']
                self.progress.emit("extract_and_process", 10)
                extracted_text = extract_text(file_path)
                if not extracted_text:
                    self.error.emit("extract_and_process", f"Failed to extract text from {os.path.basename(file_path)}")
                    return

                self.progress.emit("extract_and_process", 40)
                chunks = split_text_into_chunks(extracted_text)
                if not chunks:
                    self.error.emit("extract_and_process", "No meaningful text chunks found.")
                    return

                self.progress.emit("extract_and_process", 70)
                embeddings = generate_embeddings(chunks)
                if not embeddings:
                    self.error.emit("extract_and_process", "Failed to generate embeddings.")
                    return

                self.progress.emit("extract_and_process", 90)
                # Pass FAISS DB instance to avoid re-initialization
                faiss_db_instance = self.data['faiss_db_instance']
                faiss_db_instance.add_documents(embeddings, chunks)
                self.finished.emit("extract_and_process", os.path.basename(file_path))

            elif self.task_type == "chat_query":
                query = self.data['query']
                faiss_db_instance = self.data['faiss_db_instance']
                model = self.data.get('model', DEFAULT_LLM_MODEL)
                google_api_key = self.data.get('google_genai_api_key')

                if embedding_model is None:
                    self.error.emit("chat_query", "Embedding model not loaded. Cannot process query.")
                    return

                self.progress.emit("chat_query", 20)
                query_embedding = generate_embeddings([query])
                if not query_embedding:
                    self.error.emit("chat_query", "Failed to generate query embedding.")
                    return

                self.progress.emit("chat_query", 50)
                retrieved_context = faiss_db_instance.search(query_embedding[0], k=5) # Retrieve top 5 chunks

                self.progress.emit("chat_query", 70)
                prompt = create_rag_prompt(query, retrieved_context)

                self.progress.emit("chat_query", 90)
                llm_response = get_llm_response(
                    prompt, 
                    model=model,
                    google_genai_api_key=google_api_key
                )
                self.finished.emit("chat_query", llm_response)

        except Exception as e:
            self.error.emit(self.task_type, str(e))


if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = RAGApp()
    window.show()
    sys.exit(app.exec_())