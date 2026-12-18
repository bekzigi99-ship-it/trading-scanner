import os
import base64
import json
from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from pydantic import BaseModel
from google import genai
from google.genai import types

app = FastAPI()

client = genai.Client(api_key=os.environ.get("GEMINI_API_KEY"))

class ImageRequest(BaseModel):
    image: str

@app.get("/", response_class=HTMLResponse)
async def get_webapp():
    with open("index.html", "r", encoding="utf-8") as f:
        return f.read()

@app.post("/analyze")
async def analyze_chart(req: ImageRequest):
    image_data = req.image.split(",")[1]
    image_bytes = base64.b64decode(image_data)

    prompt = """
    Сен кәсіби трейдинг-аналитиксің. Суреттегі жапон шамдары графигін талда:
    1. Графиктегі актив атауынан нарық түрін анықта: 'OTC' жазуы болса — 'OTC Market', болмаса — 'Real Market'.
    2. OTC Market болса: қысқа мерзімді импульстерге, шамдардың ұзын көлеңкелеріне (wick) және соңғы 5-7 шамның жылдамдығына басымдық бер.
    3. Real Market болса: негізгі трендке, қолдау/қарсылық деңгейлеріне және техникалық фигураларға сүйен.
    
    Жауапты тек мына JSON форматында қайтар:
    {
        "market_type": "OTC Market немесе Real Market",
        "signal": "BUY (ЖОҒАРЫ) немесе SELL (ТӨМЕН)",
        "confidence": 85,
        "reason": "Қысқаша себебі (1 сөйлеммен)"
    }
    """

    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=[
            types.Part.from_bytes(data=image_bytes, mime_type="image/jpeg"),
            prompt
        ],
        config=types.GenerateContentConfig(response_mime_type="application/json")
    )

    return json.loads(response.text)
    
