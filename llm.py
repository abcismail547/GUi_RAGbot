import os
from typing import Literal, Optional
import google.generativeai as genai
# Remove these redundant imports:
# from google import genai
# from google.genai import types
import ollama
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

ModelType = Literal["gemma3", "gemini-2.5-flash"]

def initialize_google_genai(api_key: Optional[str] = None):
    """
    Initialize the Google GenerativeAI with the API key.
    This function now correctly configures the genai library.
    """
    api_key = api_key or os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise ValueError("Google GenAI API key not provided and GEMINI_API_KEY environment variable not set")
    
    # Correct way to configure the API key
    genai.configure(api_key=api_key)
    print("Google GenerativeAI configured successfully.") # Added for clarity

def get_llm_response(
    prompt: str, 
    model: ModelType = "gemma3",
    google_genai_api_key: Optional[str] = None
) -> str:
    """
    Sends a prompt to either Ollama server or Google Gemini API and gets a response.
    """
    try:
        if model == "gemini-2.5-flash":
            # Configure the API key first
            initialize_google_genai(google_genai_api_key)
            
            # Correct way to get a model instance and generate content
            gemini_model = genai.GenerativeModel(model_name=model)
            response = gemini_model.generate_content(contents=prompt)
            
            return response.text
            
        elif model == "gemma3":
            response = ollama.chat(model=model, messages=[
                {
                    'role': 'user',
                    'content': prompt,
                },
            ])
            return response['message']['content']
            
        else:
            return f"Error: Unsupported model {model}"
            
    # Use genai.APIError, as genai.errors.APIError is often internal
    except genai.APIError as e: 
        error_msg = f"Google GenAI API Error: {e}"
        print(error_msg)
        return f"Error: {error_msg}"
    except ollama.ResponseError as e:
        error_msg = f"Ollama Response Error: {e}"
        print(error_msg)
        return f"Error: {error_msg}. Please ensure Ollama server is running and the model is downloaded."
    except Exception as e:
        error_msg = f"Unexpected error with {model}: {e}"
        print(error_msg)
        return f"Error: {error_msg}"

# Rest of your code (create_rag_prompt and __main__ block) remains the same.

def create_rag_prompt(query: str, context: list[str]) -> str:
    """
    Creates a prompt for the LLM, augmenting the user's query with retrieved context.

    Args:
        query (str): The user's original question.
        context (list[str]): A list of relevant text chunks retrieved from the vector database.

    Returns:
        str: The augmented prompt for the LLM.
    """
    if not context:
        return (f"Based on the information you have, please answer the following question:\n\n"
                f"Question: {query}\n\n"
                f"If you don't have enough information, please state that.")

    context_str = "\n\n".join(context)
    prompt = (f"You are a helpful assistant, your name is Ragbot. Use the following pieces of information "
              f"to answer the user's question. If you don't know the answer, "
              f"just say that you don't know, don't try to make up an answer.\n\n"
              f"Context:\n{context_str}\n\n"
              f"Question: {query}\n\n"
              f"Answer:")
    return prompt

if __name__ == '__main__':
    print("--- Testing LLM Module ---")

    # Test without context - Ollama
    print("\n--- Testing Ollama (Gemma3) without context ---")
    simple_query = "What is the capital of France?"
    simple_prompt = create_rag_prompt(simple_query, [])
    print(f"Simple Prompt:\n{simple_prompt}")
    simple_response = get_llm_response(simple_prompt, model="gemma3")
    print(f"LLM Response:\n{simple_response}")

    # Test with dummy context - Ollama
    print("\n--- Testing Ollama (Gemma3) with context ---")
    dummy_context = [
        "The Eiffel Tower is a wrought-iron lattice tower on the Champ de Mars in Paris, France.",
        "Paris is known for its art museums and historical monuments.",
        "The Seine River flows through Paris."
    ]
    contextual_query = "Where is the Eiffel Tower located and what is Paris known for?"
    contextual_prompt = create_rag_prompt(contextual_query, dummy_context)
    print(f"Contextual Prompt:\n{contextual_prompt}")
    contextual_response = get_llm_response(contextual_prompt, model="gemma3")
    print(f"LLM Response:\n{contextual_response}")

    # Test Google Gemini
    print("\n--- Testing Google Gemini ---")
    try:
        gemini_response = get_llm_response(
            "Explain quantum computing in simple terms",
            model="gemini-2.5-flash",
            google_genai_api_key=os.getenv("GEMINI_API_KEY")
        )
        print(f"Gemini Response:\n{gemini_response}")
    except Exception as e:
        print(f"Gemini test failed: {e}")

    print("\nMake sure Ollama is running and 'gemma3' model is downloaded for local usage.")
    print("For Google Gemini, you need to set GEMINI_API_KEY environment variable.")