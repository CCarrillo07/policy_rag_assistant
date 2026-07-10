import logging

from typing import List, Dict, Any

from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import PydanticOutputParser
from langchain_ollama import ChatOllama

from src.config import CHAT_MODEL, RETRIEVAL_K
from src.schemas import PolicyAnswer
from src.vector_store import load_vector_store

logger = logging.getLogger(__name__)

def get_output_parser() -> PydanticOutputParser:
    return PydanticOutputParser(pydantic_object=PolicyAnswer)

def get_llm() -> ChatOllama:
    logger.info("Initializing chat model: %s", CHAT_MODEL)
    
    return ChatOllama(
        model=CHAT_MODEL,
        temperature=0
    )
    
def get_retriever():
    logger.info("Creating retriever with k=%s", RETRIEVAL_K)
    
    vector_store = load_vector_store()
    
    #Create a retriever object from the vector store.
    return vector_store.as_retriever(
        search_kwargs={"k": RETRIEVAL_K}
    )

def format_retrieved_docs(docs: List[Document]) -> str:
    formatted_docs = []
    
    for index, doc in enumerate(docs, start=1):
        source_file = doc.metadata.get("source_file", "Unknown file")
        page = doc.metadata.get("page", None)
        
        page_text = f"Page: {page +1}" if page is not None else "Page: Not available"
        
        formatted_docs.append(
            f"""
[Document {index}]
Source file: {source_file}
{page_text}
Content:
{doc.page_content}
"""
        )
    
    return "\n\n---\n\n".join(formatted_docs)
    
def build_prompt() -> ChatPromptTemplate:
    parser = get_output_parser()
    
    template= """
You are a company policy assistant.

Your task is to answer questions using only the provided policy content.

Important rules:
- Do not use outside knowledge.
- Do not guess.
- If the answer is not clearly supported by the context, set answer_found to false.
- If answer_found is false, explain that the information was not clearly found in the available policy documents.
- Include sources that support the answer.
- Keep excerpts short and directly relevant.
- If the policy is ambiguous, mention the ambiguity in limitations.
- Do not make final HR, payroll, legal, finance, or compliance decisions.
- Recommend contacting HR, Payroll, Finance, or the appropriate internal team when needed.

Policy context:
{context}

User question:
{question}

Return your answer using the following format instructions:

{format_instructions}
"""

    return ChatPromptTemplate.from_template(template).partial(
        format_instructions=parser.get_format_instructions()
    )
    
def build_rag_chain():
    prompt = build_prompt()
    llm = get_llm()
    parser = get_output_parser()
    
    return prompt | llm | parser

def serialize_sources_for_ui(docs: List[Document]) -> List[Dict[str,Any]]:
    sources = []
    
    for doc in docs:
        source_file = doc.metadata.get("source_file", "Unknown file")
        page = doc.metadata.get("page", None)
        
        sources.append({
            "source_file": source_file,
            "page": page +1 if page is not None else None,
            "content": doc.page_content
        })
        
    return sources
    
def ask_policy_question(question: str) -> Dict[str, Any]:
    
    logger.info("Received policy question: %s", question)
    
    try:
        retriever = get_retriever()
        retrieved_docs = retriever.invoke(question)
        logger.info("Retrieved policy chunks: %s", len(retrieved_docs))
        
        context = format_retrieved_docs(retrieved_docs)
        
        chain = build_rag_chain()
        
        logger.info("Generating policy answer")
        
        structured_answer = chain.invoke(
            {
                "context": context,
                "question": question
            }
        )
        
        answer_preview = structured_answer.answer.replace("\n", " ")[:300]
        
        logger.info(
            "Policy answer generated. Answer found: %s | Sources cited: %s | Answer preview: %s",
            structured_answer.answer_found,
            len(structured_answer.sources),
            answer_preview
        )
        
        return {
            "answer": structured_answer,
            "retrieved_sources": serialize_sources_for_ui(retrieved_docs)
        }
    
    except Exception:
        logger.exception("Failed to answer policy question")
        raise