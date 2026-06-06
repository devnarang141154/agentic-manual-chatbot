import os
from dotenv import load_dotenv
from groq import Groq

# Load API key from .env file
load_dotenv()

client = Groq(api_key=os.getenv("GROQ_API_KEY"))

response = client.chat.completions.create(
    model="llama-3.3-70b-versatile",
    messages=[
        {
            "role": "system",
            "content": "You are a helpful assistant that answers questions about technical manuals."
        },
        {
            "role": "user",
            "content": "What is preventive maintenance?"
        }
    ]
)

print(response.choices[0].message.content) #this extracts the text content from the agents response.