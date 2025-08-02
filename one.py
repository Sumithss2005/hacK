import os
import requests
import PyPDF2
import pptx
from urllib.parse import urlparse, parse_qs
from youtube_transcript_api import YouTubeTranscriptApi
from transformers import pipeline
from dotenv import load_dotenv
from mindmap import convert_to_mindmap  # Custom module to format mindmap text

# Load environment variables
load_dotenv()
hf_token = os.getenv("HUGGINGFACEHUB_API_TOKEN")

# =============================
# 🧠 System Prompt for AI Tutor
# =============================
SYSTEM_PROMPT = """
You are a powerful AI tutor assistant. When given educational content like PDF text, YouTube transcripts, or slides, your job is to extract useful outputs.

Your output must include:
1. 📚 Summary – Concise and clear
2. 🔑 Key Points – Bulleted list of top takeaways
3. 🧠 Explanation – Step-by-step concept explanation
4. 💡 With Example – Add real-world examples if needed
5. 🧩 Flashcards – Simple Q&A format
6. 🌳 Mindmap – As indented hierarchy text (for visualization)

Respond in a structured markdown format with headers.
"""

# =============================
# 📦 Load Granite AI Pipeline
# =============================
def load_granite_pipeline():
    granite = pipeline(
        "text-generation",
        model="ibm-granite/granite-8b-instruct",
        token=hf_token
    )
    return granite


# =============================
# 📄 Extract Text from Files
# =============================
def extract_text(source, input_type="file"):
    text = ""

    if input_type == "file":
        if source.name.endswith(".pdf"):
            reader = PyPDF2.PdfReader(source)
            text = "\n".join([page.extract_text() for page in reader.pages if page.extract_text()])
        elif source.name.endswith(".pptx"):
            prs = pptx.Presentation(source)
            for slide in prs.slides:
                for shape in slide.shapes:
                    if hasattr(shape, "text"):
                        text += shape.text + "\n"

    elif input_type == "youtube":
        video_id = parse_qs(urlparse(source).query).get("v")
        if video_id:
            transcript = YouTubeTranscriptApi.get_transcript(video_id[0])
            text = " ".join([item['text'] for item in transcript])

    return text


# =============================
# 🤖 Call AI with Prompt
# =============================
def call_ai(user_text, model="granite"):
    prompt = SYSTEM_PROMPT + f"\n\n### Input:\n{user_text}\n\n### Output:"

    if model == "granite":
        pipe = load_granite_pipeline()
        result = pipe(prompt, max_new_tokens=1024, do_sample=True)[0]['generated_text']
    else:
        # fallback to FLAN-T5 API
        endpoint = "https://api-inference.huggingface.co/models/google/flan-t5-xl"
        response = requests.post(
            endpoint,
            headers={"Authorization": f"Bearer {hf_token}"},
            json={"inputs": prompt}
        )
        if response.status_code == 200:
            result = response.json()[0]['generated_text']
        else:
            return {"summary": "Error from AI API."}

    return parse_output(result)


# =============================
# 🧾 Parse AI Response
# =============================
def parse_output(text):
    output = {
        "summary": "",
        "key_points": "",
        "explanation": "",
        "example": "",
        "flashcards": "",
        "mindmap_text": ""
    }

    sections = text.split("###")
    for section in sections:
        lower = section.lower()
        if "summary" in lower:
            output["summary"] = section.strip()
        elif "key point" in lower:
            output["key_points"] = section.strip()
        elif "explanation" in lower:
            output["explanation"] = section.strip()
        elif "example" in lower:
            output["example"] = section.strip()
        elif "flashcard" in lower:
            output["flashcards"] = section.strip()
        elif "mindmap" in lower:
            output["mindmap_text"] = convert_to_mindmap(section.strip())

    return output
