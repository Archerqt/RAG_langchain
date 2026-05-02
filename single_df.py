import pandas as pd
from langchain_ollama.llms import OllamaLLM
from langchain_experimental.agents import create_pandas_dataframe_agent

df = pd.read_csv("tech.csv")

llm = OllamaLLM(model="qwen2.5:7b-instruct")

# Создаем агента, который "видит" таблицу
agent = create_pandas_dataframe_agent(llm, df, verbose=False, allow_dangerous_code=True)

print("Чат с таблицей запущен. Введите вопрос по данным.")
print("Для выхода введите: exit, quit или выйти")

while True:
    user_question = input("\nВы: ").strip()

    if user_question.lower() in {"exit", "quit", "выйти"}:
        print("Выход из чата.")
        break

    if not user_question:
        print("Введите непустой вопрос.")
        continue

    try:
        result = agent.invoke(user_question)
        if isinstance(result, dict) and "output" in result:
            print(f"Агент: {result['output']}")
        else:
            print(f"Агент: {result}")
    except Exception as e:
        print(f"Ошибка: {e}")
