from service.llm.agent import OllamaService

agent = OllamaService()

query = (
    "Шукаю квартиру у Львові з бюджетом від 10000 до 22000 грн. "
    "Хочу світлу 1- або 2-кімнатну квартиру з індивідуальним опаленням, "
    "не на першому поверсі, бажано без комісії або з гарним ремонтом."
)

response = agent.ask(query=query)
print(response)
