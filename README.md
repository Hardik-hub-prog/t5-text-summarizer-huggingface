# t5-text-summarizer-huggingface
A text summarization web app built with a fine-tuned T5 model, Hugging Face Transformers, and FastAPI. Enter a dialogue and generate a concise summary in your browser.
# T5 Text Summarizer

A web application that turns long dialogues into concise summaries. The project uses a fine-tuned **T5-small** model for abstractive summarization and **FastAPI** to serve predictions through a browser interface.

This project brings together the full workflow from fine-tuning a pretrained Transformer in Google Colab to loading the saved model for inference in a web app.

## Features

- Paste a dialogue into the web interface and generate a summary.
- Generate summaries with an encoder-decoder Transformer that can rephrase the input.
- Load the saved model and tokenizer locally so the app can run without retraining.

## How it works

1. **Prepare the data.** Use paired dialogues and reference summaries as inputs and targets for training.
2. **Fine-tune T5-small.** Use Hugging Face Transformers and PyTorch in Google Colab.
3. **Save the model and tokenizer.** Export both to the same folder with `save_pretrained()`.
4. **Run inference.** FastAPI receives the input, tokenizes it, generates a summary, and returns it to the web page.

## Tech stack

| Component | Tools |
| --- | --- |
| Model | T5-small, Hugging Face Transformers |
| Training and inference | Python, PyTorch |
| Training environment | Google Colab |
| Backend | FastAPI, Uvicorn |
| Frontend | HTML, CSS, Java Script|

## Run locally

1. Install the project dependencies.

   ```bash
   pip install -r requirements.txt
   ```

2. Download or export the saved model and tokenizer from Google Drive. Put both in the `saved_summary_model/` folder and make sure the model path in the backend points to it.

3. Start the development server.

   ```bash
   python -m uvicorn app:app --reload
   ```

   This command assumes `app.py` contains the FastAPI instance named `app`. If your file is `main.py`, use `main:app` instead.

4. Open [http://127.0.0.1:8000](http://127.0.0.1:8000) and submit a dialogue.

## Example

**Input**

> Maya: Can we move tomorrow’s meeting to 3 PM?  
> Arjun: Yes. I’ll update the calendar invite and let the team know.

**Illustrative summary**

> Maya and Arjun agreed to move tomorrow’s meeting to 3 PM. Arjun will update the invite and notify the team.

## Limitations

The model was fine-tuned on dialogues, so its performance may vary on articles and other long-form text. Generated summaries can omit details or misstate facts. Check them against the original text when accuracy matters.
