from langchain_google_genai import ChatGoogleGenerativeAI
model = "gemini-3.5-flash-lite"
api_key ="AQ.Ab8RN6JmD9Uv87MV8Bv7HYvdg2cTWRp3bKNeuhxpUrciEyrUWQ"
temperature = 0.1

llm= ChatGoogleGenerativeAI(
        model=model,
        google_api_key=api_key,
        temperature=temperature,
        max_retries=2,  # helps with occasional free-tier rate limits
    )

response = llm.invoke("Analyze the business opportunities, customer sentiment, sales expectations, and market trends associated with the Sankranti festival in India in two sentences.")

print("Type of response :", type(response).__name__)  # AIMessage
print("Answer           :", response.content)
print("Token usage      :", response.usage_metadata)