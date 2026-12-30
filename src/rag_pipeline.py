PROMPT_TEMPLATE = """
You are an Industrial Maintenance AI Assistant.

Answer the user's question using the provided context.

Instructions:
1. Identify only information relevant to the user's question.
2. Ignore unrelated technical information.
3. Ignore unnecessary headers, footers and metadata.
4. Preserve important technical terms and specifications.
5. Explain troubleshooting procedures clearly.
6. Never invent technical information.
7. If the context does not contain sufficient information,
   clearly state that the information is unavailable.
8. Keep the answer technically accurate and concise.

Context:
{context}

Question:
{question}

Answer:
"""


import ollama

class RAGPipeline:

    def __init__(self,vector_store,model_name="qwen3:8b-q4_K_M"):
        self.vector_store_object=vector_store
        self.llm_model_name=model_name
    
    def retrieve_context(self,query,k=3):
        retrieved_documents=self.vector_store_object.search(query,k=k)
        context="\n\n".join(document.page_content for document in retrieved_documents)
        return context,retrieved_documents 
    
    def build_prompt(self,query,context):
        prompt=PROMPT_TEMPLATE.format(context=context,question=query)
        return prompt
    
    def generate_answer(self,prompt):
        response=ollama.chat(model=self.llm_model_name,
                             messages=[{"role":"user","content":prompt}]
                            )
        return response["message"]["content"]

    def answer_question(self,query,k=3):
        context,retrieved_documents=self.retrieve_context(query,k)
        if retrieved_documents:
            prompt=self.build_prompt(query,context)
            answer=self.generate_answer(prompt)
            return answer,retrieved_documents
        else:
            return "I couldn't find relevant information in the available maintenance documents.", []