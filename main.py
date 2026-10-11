from service.llm.agent import OllamaService

agent = OllamaService()

query = (
    "Шукаю 1- або 2-кімнатну квартиру у Львові (бажано Франківський район або Сихів) "
    "з бюджетом від 10000 до 22000 грн, площею від 38 м², не на першому поверсі, "
    "де можна з котиком і бажано без комісії."
)

response = agent.ask(query=query)
print(response)
