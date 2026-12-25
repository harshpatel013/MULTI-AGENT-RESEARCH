from dotenv import load_dotenv
from groq import Groq

load_dotenv()
client = Groq()  # picks up GROQ_API_KEY automatically

for m in client.models.list().data:
    print(m.id)