from src.rag_chain import ask_policy_questions

def main():
    question = "What is the Eligibility Criteria for a Udemy License?"
    
    result = ask_policy_questions(question)
    
    print("\n=== ANSWER ===")
    print(result["answer"])
    
    print("\n=== RETRIEVED SOURCES ====")
    for index, source in enumerate(result["retrieved_sources"], start=1):
        print(f"\nSource #{index}")
        print(f"File: {source['source_file']}")
        print(f"Page: {source['page']}")
        print("Content preview:")
        print(source["content"][:500])
        
if __name__ == "__main__":
    main()