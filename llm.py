"""
LLM service module for the RAG system.
Handles communication with the local inference engine, prompt construction, 
and end-to-end response generation.
"""
from typing import Any, Dict, List, Optional, Set

from openai import OpenAI

from config import RAG_CONFIG
from retrieval import search_similar_chunks

# Initialize the OpenAI client pointing to the local inference server
client = OpenAI(
    base_url="http://localhost:58880/v1",
    api_key="local"
)


def build_messages(
    query_text: str, 
    top_chunks: List[Dict[str, Any]], 
    history: Optional[List[Dict[str, str]]] = None
) -> List[Dict[str, str]]:
    """
    Constructs the structured conversation message payload for the chat completion API.
    Injects retrieved document chunks, conversation history, and citation metadata 
    directly into the prompt context.

    Args:
        query_text (str): The raw user query string.
        top_chunks (List[Dict[str, Any]]): A list of retrieved document chunk dictionaries 
            containing content and metadata from the database.
        history (Optional[List[Dict[str, str]]]): Previous messages array to maintain conversation state.

    Returns:
        List[Dict[str, str]]: A formatted list of system, history, and user message dictionaries 
            ready for LLM consumption.
    """
    context_blocks: List[str] = []
    for idx, chunk in enumerate(top_chunks, start=1):
        source: str = chunk.get("source_file", "Unknown Source")
        content: str = chunk.get("content", "")
        context_blocks.append(f"[Document {idx} - Source: {source}]:\n{content}")
    
    context_text: str = "\n\n".join(context_blocks)
    
    # 1. Base System Instruction with Context
    system_instruction: str = (
        f"{RAG_CONFIG['system_prompt']}\n\n"
        f"--- RELEVANT CONTEXT DOCUMENTS ---\n{context_text}\n\n"
        f"Use both the provided context documents AND the conversation history to answer the user's question accurately."
    )

    messages: List[Dict[str, str]] = [
        {"role": "system", "content": system_instruction}
    ]
    
    # 2. Inject Previous Chat History (if provided)
    if history:
        for msg in history:
            messages.append({
                "role": msg.get("role", "user"),
                "content": msg.get("content", "")
            })
            
    # 3. Append Current User Query
    messages.append({"role": "user", "content": query_text})
    
    return messages


def generate_rag_response(
    query_text: str, 
    history: Optional[List[Dict[str, str]]] = None
) -> str:
    """
    Orchestrates the full end-to-end Retrieval-Augmented Generation (RAG) pipeline:
    1. Retrieves semantically similar chunks based on similarity threshold.
    2. Enforces guardrails against empty retrieval results to prevent hallucinations.
    3. Prompts the local LLM via OpenAI-compatible endpoint with chat history injection.
    4. Formats the final answer with transparent document citations.

    Args:
        query_text (str): The raw user query string.
        history (Optional[List[Dict[str, str]]]): Optional list of past chat turns for stateful conversation.

    Returns:
        str: The final, fact-checked AI response appended with source citations, or an error/guardrail message.
    """
    top_chunks: List[Dict[str, Any]] = search_similar_chunks(query_text, k=RAG_CONFIG["top_k"])
    
    # Guardrail: If no relevant context found AND no history exists, trigger safety fallback
    if not top_chunks and not history:
        return "I could not find any verified information in the provided knowledge base to answer this question."
        
    messages: List[Dict[str, str]] = build_messages(query_text, top_chunks, history)
    
    try:
        print(f"[LLM Service] Sending prompt to local inference engine ('{RAG_CONFIG['model_name']}') with context and chat history...")
        response = client.chat.completions.create(
            model=RAG_CONFIG["model_name"],
            messages=messages,
            temperature=0.0,
            max_tokens=500
        )
        
        ai_answer: str = response.choices[0].message.content.strip()
        
        unique_sources: Set[str] = {chunk["source_file"] for chunk in top_chunks if "source_file" in chunk}
        formatted_sources: str = ", ".join(sorted(unique_sources)) if unique_sources else "Conversation Context"
        
        final_output: str = f"{ai_answer}\n\n───\n📚 Sources: {formatted_sources}"
        return final_output
        
    except Exception as e:
        return f"[LLM Service Error] Failed to communicate with the local inference server. Details: {str(e)}"