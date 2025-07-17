import fitz  # PyMuPDF
import pytesseract
from PIL import Image
import os

# Configure Tesseract path if it's not in your system's PATH
# For Windows, it might look like: r'C:\Program Files\Tesseract-OCR\tesseract.exe'
# For macOS/Linux, if installed via brew/apt, it might be automatically found.
# If you get a TesseractNotFoundError, uncomment and set this line:
# pytesseract.pytesseract.tesseract_cmd = r'/path/to/your/tesseract.exe'

def extract_text_from_pdf(pdf_path: str) -> str:
    """
    Extracts text from a PDF file using PyMuPDF.

    Args:
        pdf_path (str): The path to the PDF file.

    Returns:
        str: The extracted text content.
    """
    text = ""
    try:
        document = fitz.open(pdf_path)
        for page_num in range(document.page_count):
            page = document.load_page(page_num)
            text += page.get_text()
        document.close()
    except Exception as e:
        print(f"Error extracting text from PDF {pdf_path}: {e}")
        return ""
    return text

def extract_text_from_image(image_path: str) -> str:
    """
    Extracts text from an image file using PyTesseract OCR.

    Args:
        image_path (str): The path to the image file.

    Returns:
        str: The extracted text content.
    """
    text = ""
    try:
        img = Image.open(image_path)
        text = pytesseract.image_to_string(img)
    except pytesseract.TesseractNotFoundError:
        print("Tesseract is not installed or not in your PATH. Please install it.")
        print("Refer to the setup instructions in the project documentation.")
        return ""
    except Exception as e:
        print(f"Error extracting text from image {image_path}: {e}")
        return ""
    return text

def extract_text_from_txt(txt_path: str) -> str:
    """
    Reads and returns the content of a plain text file.

    Args:
        txt_path (str): The path to the text file.

    Returns:
        str: The content of the text file.
    """
    try:
        with open(txt_path, 'r', encoding='utf-8') as f:
            text = f.read()
    except Exception as e:
        print(f"Error reading text file {txt_path}: {e}")
        return ""
    return text

def extract_text(file_path: str) -> str:
    """
    Determines the file type and calls the appropriate extraction function.

    Args:
        file_path (str): The path to the file (PDF, TXT, or Image).

    Returns:
        str: The extracted text content, or an empty string if extraction fails.
    """
    if not os.path.exists(file_path):
        print(f"File not found: {file_path}")
        return ""

    file_extension = os.path.splitext(file_path)[1].lower()

    if file_extension == '.pdf':
        return extract_text_from_pdf(file_path)
    elif file_extension == '.txt':
        return extract_text_from_txt(file_path)
    elif file_extension in ['.png', '.jpg', '.jpeg', '.gif', '.bmp', '.tiff']:
        return extract_text_from_image(file_path)
    else:
        print(f"Unsupported file type: {file_extension}")
        return ""

if __name__ == '__main__':
    # Example Usage:
    # Create dummy files for testing
    with open("example.txt", "w") as f:
        f.write("This is a sample text file.\nIt has multiple lines.")
    # You would need a PDF and an image file for full testing.
    # For now, let's just test the text file.

    print("--- Testing Text Extraction ---")
    extracted_txt = extract_text("example.txt")
    print(f"Extracted from TXT:\n{extracted_txt[:100]}...")

    # Clean up dummy file
    os.remove("example.txt")

    # To test PDF and Image, replace with actual paths:
    # extracted_pdf = extract_text("path/to/your/document.pdf")
    # print(f"Extracted from PDF:\n{extracted_pdf[:100]}...")

    # extracted_img = extract_text("path/to/your/image_with_text.png")
    # print(f"Extracted from Image:\n{extracted_img[:100]}...")
