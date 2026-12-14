"""Print the Gemini models available to your API key.

Use the output to fill GEMINI_MODEL (a 'generateContent' model, e.g. a Flash
model that is not a preview) and GEMINI_EMBEDDING_MODEL (an 'embedContent'
model) in your .env file. Remove the 'models/' prefix.
"""
import os

from dotenv import load_dotenv
from google import genai

load_dotenv()

client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

generation, embedding = [], []

for model in client.models.list():

    actions = model.supported_actions or []

    if "generateContent" in actions:
        generation.append(model.name)

    if "embedContent" in actions:
        embedding.append(model.name)

print("Generation models (GEMINI_MODEL):")
for name in generation:
    print("  ", name)

print("\nEmbedding models (GEMINI_EMBEDDING_MODEL):")
for name in embedding:
    print("  ", name)
