import pandas as pd
from langchain_ollama.llms import OllamaLLM
from langchain_experimental.agents import create_pandas_dataframe_agent

df1 = pd.read_csv("tech.csv")
df2 = pd.read_csv("metrics.csv")

llm = OllamaLLM(model="qwen2.5:7b-instruct")

COMMON_PROMPT = (
    "Ты аналитик данных. Работай только с предоставленными датафреймами, сам решай из какого датафрейма брать данные, исходя из вопроса пользователя."
    "Перед выполнением операций с датафреймами всегда сначала смотри названия колонок, чтобы не ошибиться. Проверяй расчеты и явно указывай, из какого датафрейма взяты данные."
    "Отвечай и думай строго на русском языке. Никогда не используй китайский или английский, кроме названий колонок/терминов из данных."
)

DATAFRAME_DESCRIPTIONS = {
    "df1": "источник данных: tech.csv: справочник по технике.",
    "df2": "источник данных: metrics.csv: метрики по технике.",
}


def build_agent_input(user_question: str) -> str:
    dataframe_context = "\n".join(
        [f"- {name}: {description}" for name, description in DATAFRAME_DESCRIPTIONS.items()]
    )
    return (
        f"{COMMON_PROMPT}\n\n"
        f"Описание датафреймов:\n{dataframe_context}\n\n"
        f"Вопрос пользователя: {user_question}"
    )

# Создаем агента, который "видит" таблицу
agent = create_pandas_dataframe_agent(llm, [df1, df2], verbose=True, allow_dangerous_code=True)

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
        prompt_with_context = build_agent_input(user_question)
        result = agent.invoke(prompt_with_context)
        if isinstance(result, dict) and "output" in result:
            print(f"Агент: {result['output']}")
        else:
            print(f"Агент: {result}")
    except Exception as e:
        print(f"Ошибка: {e}")
