from langchain.chains import RetrievalQA
from langchain_openai import ChatOpenAI
from src.prompt_template import get_anime_prompt
from config.config import OPENAI_API_KEY, OPENAI_MODEL_NAME

class AnimeRecommender:
    def __init__(self, retriever):
        # Initialize the OpenAI LLM (ChatGPT)
        self.llm = ChatOpenAI(
            api_key=OPENAI_API_KEY,
            model=OPENAI_MODEL_NAME,
            temperature=0
        )
        # Load the anime-specific prompt template
        self.prompt = get_anime_prompt()

        # Create RetrievalQA chain
        self.qa_chain = RetrievalQA.from_chain_type(
            llm=self.llm,
            chain_type="stuff",
            retriever=retriever,
            return_source_documents=True,
            chain_type_kwargs={"prompt": self.prompt}
        )

    def get_recommendation(self, query: str):
        # Pass the query into the chain and return the result
        result = self.qa_chain({"query": query})
        return result['result']