import pandas as pd
from langchain_openai import ChatOpenAI
from langchain_experimental.agents import create_pandas_dataframe_agent

# Загружаем несколько файлов
df1 = pd.read_csv("users.csv")
df2 = pd.read_csv("orders.csv")

llm = ChatOpenAI(model="gpt-4o", temperature=0)

# Передаем список [df1, df2]
agent = create_pandas_dataframe_agent(
    llm, 
    [df1, df2], 
    verbose=True, 
    allow_dangerous_code=True
)

# Теперь можно задавать вопросы по обоим файлам сразу
agent.invoke("Найди имена пользователей из первого файла, которые сделали заказы во втором")
