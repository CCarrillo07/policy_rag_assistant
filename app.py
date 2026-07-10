import logging
from src.logger_config import setup_logging

import streamlit as st

from src.rag_chain import ask_policy_question
from src.schemas import PolicyAnswer

logger = logging.getLogger(__name__)

def render_page_config() -> None:
    st.set_page_config(
        page_title="Motivus Policy Assistant",
        layout="wide"
    )
    
def render_header() -> None:
    st.title("Motivus Policy Assistant")
    
    st.write(
        "Ask questions about company policy documents stored."
    )
    
    st.info(
        "This assistant answers only from Motivus policies. \n\n"
        "For official decisions, confirm with HR, Payroll, Finance, or the appropriate internal team."
    )
    
def render_policy_answer(policy_answer: PolicyAnswer) -> None:
    st.subheader("Answer")
    
    if policy_answer.answer_found:
        st.success("Answer found in the policy documents.")
    else: 
        st.warning("The answer was not clearly found in the policy documents.")
        
    st.write(policy_answer.answer)
        
    st.subheader("Limitations")
    st.write(policy_answer.limitations)
        
    st.subheader("Sources cited by the model")
        
    if not policy_answer.sources:
        st.write("No sources were cited by the model.")
        
    for source in policy_answer.sources:
        page_text = f", page {source.page}" if source.page else ""
        st.markdown(f"**{source.source_file}{page_text}**")
        st.caption(source.excerpt)

def render_retrieved_sources(retrieved_sources) -> None:
    with st.expander("Retrieved chunks used as context"):
        for index, source in enumerate(retrieved_sources, start=1):
            page_text = f", page {source['page']}" if source["page"] else ""
            
            st.markdown(f"### Chunk {index}: {source['source_file']}{page_text}")
            st.write(source["content"])
            
            
def render_question_form() -> None:
    question = st.text_input(
        "Ask a policy question:",
        placeholder="What is the eligibility criteria for Coursera license?"
    )
    
    ask_button = st.button("Ask", type= "primary")
    
    if not ask_button:
        return
    
    if not question.strip():
        st.warning("Please enter a question.")
        return
    
    with st.spinner("Searching policy documents..."):
        result = ask_policy_question(question)
        
    render_policy_answer(result["answer"])
    #render_retrieved_sources(result["retrieved_sources"]) 
    

def main() -> None:
    setup_logging()
    logger.info("Starting Streamlit policy assistant app")
    render_page_config()
    render_header()
    render_question_form()
    
if __name__ == "__main__":
    main()