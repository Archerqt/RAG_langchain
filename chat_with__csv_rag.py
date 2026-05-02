from langchain_ollama.llms import OllamaLLM
from langchain_core.prompts import ChatPromptTemplate
from vector import retriever

model = OllamaLLM(model="qwen2.5:7b-instruct")

template = """
Вы — аналитик по данным о тяжелой технике.

Вот некоторые релевантные записи из базы данных: {tech}

Вот вопрос, на который нужно ответить: {question}
"""
prompt = ChatPromptTemplate.from_template(template)
chain = prompt | model

while True:
    print("\n\n-------------------------------")
    question = input("Ask your question (q to quit): ")
    print("\n\n")
    if question == "q":
        break
    
    tech = retriever.invoke(question)
    result = chain.invoke({"tech": tech, "question": question})
    print(result)