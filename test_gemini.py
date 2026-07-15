from google import genai
from dotenv import load_dotenv
from PIL import Image
import os

load_dotenv()

client = genai.Client(
    api_key=os.getenv("GEMINI_API_KEY")
)

try:
    image = Image.open("test_chicken.png")

    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=[
            image,
            """
            Analyze this poultry image.

            Give:
            1. Observations
            2. Possible health concerns
            3. Recommendations
            """
        ]
    )

    print("\n===== SUCCESS =====\n")
    print(response.text)

except Exception as e:
    print("\n===== ERROR =====\n")
    print(e)