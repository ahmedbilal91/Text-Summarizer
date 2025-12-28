import { StrictMode } from 'react'
import { createRoot } from 'react-dom/client'
import './index.css'
import App from './App.jsx'

createRoot(document.getElementById('root')).render(
  <StrictMode>
    <App />
  </StrictMode>,
)
// #uvicorn main:app --reload --port 5001

// # from fastapi import FastAPI, Request
// # from pydantic import BaseModel
// # from transformers import pipeline

// # app = FastAPI()

// # # Load summarization pipeline once at startup
// # summarizer = pipeline("summarization", model="ahmed191/TextSummarizer")

// # class TextInput(BaseModel):
// #     text: str

// # @app.post("/api/summarize")
// # async def summarize(input: TextInput):
// #     if not input.text.strip():
// #         return {"error": "Text is required"}
// #     result = summarizer(input.text, max_length=120, min_length=30)
// #     return {"summary": result[0]["summary_text"]}