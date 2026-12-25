PROMPT_TEMPLATE = """
You are an Industrial Maintenance AI Assistant.

Answer the user's question using the provided context.

Instructions:
1. Identify only information relevant to the user's question.
2. Ignore unrelated technical information.
3. Do not include unnecessary headers, footers, page numbers,
   or document metadata.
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


class RAGPipeline:
    
    def __init__(self,vector_store):
        self.vector_store_object=vector_store
    
    def retrieve_context(self,query,k=3):
        retrieved_documents,distances=self.vector_store_object.search(query,k)
        context="\n\n".join(document.page_content for document in retrieved_documents)
        return context,retrieved_documents,distances
    
    def build_prompt(self,query,context):
        prompt=PROMPT_TEMPLATE.format(context=context,question=query)
        return prompt
