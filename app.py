from fastapi import FastAPI, Request
from pydantic import BaseModel
from transformers import T5ForConditionalGeneration , T5Tokenizer
import torch
import re
from fastapi.templating import Jinja2Templates #UI Render
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles

#intialize our FASTAPI  App

app = FastAPI(title = "Text Summarizer App" , description = "Text Summarization using T5" , version = "1.0")

#model and Tokenizer load

model = T5ForConditionalGeneration.from_pretrained("./saved_summary_model")
tokenizer = T5Tokenizer.from_pretrained("./saved_summary_model")

#  your T5 imports are working in VS Code. You can now load your saved model and tokenizer from Colab for local inference without retraining.

#device

if torch.backends.mps.is_available():
    device = torch.device("mps")
elif torch.cuda.is_available():
    device = torch.device("cuda")
else:
    device = torch.device("cpu")

model.to(device)

#templating

templates = Jinja2Templates(directory = ".")

#Input schema(format) for dialogue = string

class DialogueInput(BaseModel):
    dialogue: str  # this class tell what an API expecting , so here API expecting a string

# clean data
def clean_data(text):
    text = re.sub(r"\r\n" , " " , text)  #lines
    text = re.sub(r"\s+" , " " , text) # spaces
    text = re.sub(r"<.*?>" , " " , text) # html tags p1 ,h1
    text = text.strip().lower()
    return text

# Testing our Model, Test the core logic for Sumarrization

def summarize_dialogue(dialogue : str) -> str:
  dialogue = clean_data(dialogue) # clean data

  # Tokenize data into token id
  inputs = tokenizer(dialogue, padding="max_length", max_length=512, truncation=True, return_tensors="pt").to(device)

  # token id generate pass trained model & generate summary in the form of tokens id
  model.to(device)
  target = model.generate(
    input_ids=inputs["input_ids"],
    attention_mask=inputs["attention_mask"],
    max_length=150,
    num_beams=4,
    early_stopping=True
  )

  # summary genrate token id - decode into text(summary)
  summary = tokenizer.decode(target[0], skip_special_tokens=True) # EOS
  return summary

# API ENDPOINTS

@app.post("/summarize/")
async def summarize(dialogue_input: DialogueInput):
   summary = summarize_dialogue(dialogue_input.dialogue) # here it is going to return summary
   return {"summary" : summary}  # this summary going to return as json object to the frontend
# summary return to the client side(User interface)

# @app.get("/" , response_class= HTMLResponse)
# async def home(request: Request):
#    return templates.TemplateResponse("index.html" , {"request" : request})

@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    return templates.TemplateResponse(
        request=request,
        name="index.html",
    )