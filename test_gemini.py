
import os
from dotenv import load_dotenv
from google import genai

# Load environment variables
load_dotenv()

# Get API key
api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    raise ValueError("Gemini API key not found! Check your .env file.")

# Create Gemini client
client = genai.Client(api_key=api_key)

try:
    # Send question to Gemini
    response = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents="Explain Python in two simple sentences."
    )

    # Display response
    print("\nGemini Response:")
    print(response.text)

except Exception as e:
    print("\nGemini API Error:")
    print(e)

finally:
    client.close()
