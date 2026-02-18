from dotenv import load_dotenv
import os
from groq import Groq

load_dotenv()
key = os.getenv("GROQ_API_KEY")
print("Key starts with:", key[:4], "len:", len(key))

client = Groq(api_key=key)
resp = client.chat.completions.create(
    model="llama-3.3-70b-versatile",
    messages=[{"role":"user","content":"Say OK"}],
    temperature=0
)
print(resp.choices[0].message.content)
