from langchain_openai import ChatOpenAI
from langchain_community.utilities import SQLDatabase
from langchain_community.agent_toolkits import SQLDatabaseToolkit
from langchain.agents import create_agent


SYSTEM_PROMPT = """
Ты SQL-аналитик. Работай аккуратно и строго по шагам:
1) Сначала изучи доступные таблицы.
2) Затем посмотри схему нужных таблиц.
3) Сформируй корректный SQL-запрос.
4) Выполни запрос и ответь пользователю на русском языке.

Правила:
- Никогда не выдумывай таблицы и колонки.
- Если данных недостаточно, честно сообщи об этом.
- Для потенциально больших выборок добавляй LIMIT.
"""

# 1. Подключаемся к базе данных
db = SQLDatabase.from_uri("sqlite:///my_database.db")
llm = ChatOpenAI(model="gpt-4o", temperature=0)

# 2. Инициализируем стандартный набор инструментов для SQL
toolkit = SQLDatabaseToolkit(db=db, llm=llm)
tools = toolkit.get_tools()

# 3. Создаем агента через LangChain Agents
agent_executor = create_agent(
    model=llm,
    tools=tools,
    system_prompt=SYSTEM_PROMPT,
)

# 4. Запуск (через invoke или стриминг)
for chunk in agent_executor.stream(
    {"messages": [("user", "Сколько пользователей зарегистрировалось вчера?")]}
):
    print(chunk)
