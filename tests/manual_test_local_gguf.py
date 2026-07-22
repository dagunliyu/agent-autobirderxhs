import os
from autobirderxhs.skills.rag_knowledge import rag_knowledge_skill, RAGKnowledgeInput

# Configure the local GGUF path in the environment to override OpenAI logic
os.environ["LOCAL_GGUF_PATH"] = r"C:\Users\ibe\Projects\Proj_AI\LLM-Deploy\llamacpp\Llama-3.2-1B-Instruct-Q4_K_M.gguf"

if __name__ == "__main__":
    print(f"Testing Local GGUF Model with path: {os.environ['LOCAL_GGUF_PATH']}\n")
    
    # Example 1: Use regular similarity search (Requires no LLM to demonstrate local embedding retrieval mechanism)
    params = RAGKnowledgeInput(
        query="小白鹭的长相特征",
        search_type="similarity",
        limit=2
    )

    print("--- [Test 1: Standard Similarity Search] ---")
    result = rag_knowledge_skill.execute(params)
    print(result.formatted_context)
    
    # Example 2: Use Multi-Query (This will invoke the LOCAL LLM defined in LOCAL_GGUF_PATH to generate variants)
    params_mq = RAGKnowledgeInput(
        query="朱鹮吃什么",
        search_type="multi_query",
        limit=2
    )

    print("\n--- [Test 2: Multi-Query Search powered by Local GGUF LLM] ---")
    print("Sending request to LLM to expand query variants...")
    result_mq = rag_knowledge_skill.execute(params_mq)
    print(result_mq.formatted_context)
