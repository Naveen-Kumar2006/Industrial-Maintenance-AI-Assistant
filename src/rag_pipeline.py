class RAGPipeline:
    def __init__(self,vector_store):
        self.vector_store_object=vector_store
    def retrieve_context(self,query,k=3):
        retrieved_documents,distances=self.vector_store_object.search(query,k)
        context="\n\n".join(document.page_content for document in retrieved_documents)
        return context,retrieved_documents,distances