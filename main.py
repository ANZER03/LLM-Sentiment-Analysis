# %%
import os

from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.messages import HumanMessage, AIMessage, SystemMessage

load_dotenv()



# Simple prompt (Text to text)


# %%
model = ChatGoogleGenerativeAI(
    model="gemini-3-flash-preview",
    temperature=0,
    api_key=os.getenv("GOOGLE_API_KEY"),
)

result = model.invoke("Hello, how are you?")

print(result.content[0]["text"])

# %%

zero_shot_model = ChatGoogleGenerativeAI(
    model="gemini-3-flash-preview",
    temperature=0,
    api_key=os.getenv("GOOGLE_API_KEY"),
)

messages = [
    SystemMessage(content="You are a helpful assistant."),
    HumanMessage(content="Hello, how are you?"),
]

result = zero_shot_model.invoke(messages)

print(result.content[0]["text"])


# %%

## Few Shot example


few_shot_model = ChatGoogleGenerativeAI(
    model="gemini-3-flash-preview",
    temperature=0,
    api_key=os.getenv("GOOGLE_API_KEY"),
)

messages = [
    SystemMessage(content="You are a helpful assistant."),
    HumanMessage(content="Hello, how are you?"),
    AIMessage(content="I am doing great, thank you!"),
    HumanMessage(content="What is the capital of France?"),
    AIMessage(content="The capital of France is Paris."),
    HumanMessage(content="What is the capital of Germany?"),
    AIMessage(content="The capital of Germany is Berlin."),
    HumanMessage(content="What is the capital of Italy?"),
    AIMessage(content="The capital of Italy is Rome."),
    HumanMessage(content="What is the capital of Spain?"),
    AIMessage(content="The capital of Spain is Madrid."),
    HumanMessage(content="What is the capital of Portugal?"),
]

result = few_shot_model.invoke(messages)

print(result.content[0]["text"])

# %%

## Text To Image Prompt

from google import genai
from google.genai import types
from PIL import Image

client = genai.Client(api_key=os.getenv("GOOGLE_API_KEY"))

prompt = ("Create a picture of a nano banana dish in a fancy restaurant with a Gemini theme")
response = client.models.generate_content(
    model="gemini-3.1-flash-image-preview",
    contents=[prompt],
)

from IPython.display import display, Image as IPyImage

for part in response.parts:
    if part.text is not None:
        print(part.text)
    elif part.inline_data is not None:
        image = part.as_image()
        image.save("generated_image.png")
        display(IPyImage("generated_image.png"))
# %%

## Image To Image Prompt

prompt = (
    "add a cat to the image",
)

image = Image.open("generated_image.png")

response = client.models.generate_content(
    model="gemini-3.1-flash-image-preview",
    contents=[prompt, image],
)

for part in response.parts:
    if part.text is not None:
        print(part.text)
    elif part.inline_data is not None:
        image = part.as_image()
        image.save("generated_image_2.png")
        display(IPyImage("generated_image_2.png"))