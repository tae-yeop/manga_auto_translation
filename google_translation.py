from google import genai
from google.genai import types

import PIL.Image

# https://ai.google.dev/gemini-api/docs/vision?hl=ko&lang=python
# 다중 이미지를 넣고 글자의 bbox 좌표까지 리턴 받으면 될듯

if __name__ == "__main__":
    image = PIL.Image.open('/path/to/image.png')

    client = genai.Client(api_key="GEMINI_API_KEY")
    response = client.models.generate_content(
        model="gemini-2.0-flash",
        contents=["What is this image?", image])

    print(response.text)