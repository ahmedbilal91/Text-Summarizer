from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from pydantic import BaseModel
from summarizer import summarize_text, summarize_url, summarize_pdf
import shutil
import tempfile
import os
from pathlib import Path
import uuid
import re
try:
    import docx
except Exception:
    docx = None

app = FastAPI()

class TextInput(BaseModel):
    text: str
    length: str = "medium"  # short, medium, long

def validate_content(content: str) -> None:
    """Validate that content meets minimum requirements and isn't gibberish."""
    text = content.strip()
    if not text:
        raise HTTPException(status_code=400, detail="Content is empty")
    if len(text) < 50:
        raise HTTPException(status_code=400, detail="Content must be at least 50 characters long")
    if not re.search(r"[a-zA-Z0-9]", text):
        raise HTTPException(status_code=400, detail="Content must contain meaningful text (letters or numbers)")

    words = re.findall(r"\b\w+\b", text)
    if len(words) < 10:
        raise HTTPException(status_code=400, detail="Please provide at least 10 words of content")

    vowel_words = [w for w in words if re.search(r"[aeiouAEIOU]", w)]
    if len(words) and (len(vowel_words) / len(words)) < 0.6:
        raise HTTPException(status_code=400, detail="Text appears nonsensical; please provide clearer content")

@app.post("/api/summarize")
async def summarize(input: TextInput):
    validate_content(input.text)
    try:
        summary = summarize_text(
            input.text,
            length=input.length,
        )
        return {"summary": summary}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Summarization failed: {e}")


@app.post("/api/summarize-url")
async def summarize_from_url(url: str = Form(...), length: str = Form("medium")):
    if not url or not url.strip():
        raise HTTPException(status_code=400, detail="URL is required")
    
    # Basic URL format validation
    url = url.strip()
    if not (url.startswith("http://") or url.startswith("https://")):
        raise HTTPException(status_code=400, detail="URL must start with http:// or https://")
    
    try:
        summary = summarize_url(url, length=length)
        return {"summary": summary}
    except HTTPException:
        raise
    except ValueError as e:
        # User-friendly errors from summarizer
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        # Catch-all for unexpected errors
        raise HTTPException(status_code=500, detail="Failed to process the URL. Please try a different URL or check if the webpage is accessible.")

@app.post("/api/summarize-file")
async def summarize_from_file(file: UploadFile = File(...), length: str = Form("medium")):
    """Accept .pdf, .txt, .docx (best effort). For .doc, please convert to .docx."""
    # Use a unique, safe temp filename to avoid collisions.
    temp_dir = tempfile.gettempdir()
    original_name = (file.filename or "upload").strip()
    ext = Path(original_name).suffix.lower()
    temp_path = os.path.join(temp_dir, f"upload_{uuid.uuid4().hex}{ext}")
    try:
        with open(temp_path, "wb") as f:
            shutil.copyfileobj(file.file, f)

        if ext == ".pdf":
            # Extract text from PDF to validate before summarizing
            text_parts = []
            import pdfplumber
            with pdfplumber.open(temp_path) as pdf:
                for page in pdf.pages:
                    page_text = page.extract_text()
                    if page_text:
                        text_parts.append(page_text)
            full_text = "\n".join(text_parts)
            validate_content(full_text)
            summary = summarize_pdf(temp_path, length=length)
            return {"summary": summary}
        elif ext == ".txt":
            with open(temp_path, "r", encoding="utf-8", errors="ignore") as tf:
                text = tf.read()
            validate_content(text)
            summary = summarize_text(text, length=length)
            return {"summary": summary}
        elif ext == ".docx":
            if docx is None:
                raise HTTPException(
                    status_code=500,
                    detail="python-docx is not installed on the server; install with 'pip install python-docx'",
                )
            try:
                doc = docx.Document(temp_path)
                full_text = []
                for para in doc.paragraphs:
                    if para.text:
                        full_text.append(para.text)
                text = "\n".join(full_text)
                validate_content(text)
                summary = summarize_text(text, length=length)
                return {"summary": summary}
            except HTTPException:
                raise
            except Exception as e:
                # Return a user-facing error instead of a generic 500 for common docx issues.
                raise HTTPException(status_code=400, detail=f"Failed to read .docx: {e}")
        elif ext == ".doc":
            raise HTTPException(status_code=400, detail="Please convert .doc files to .docx or upload .pdf/.txt/.docx")
        else:
            raise HTTPException(status_code=400, detail="Unsupported file type. Supported: .pdf, .txt, .docx")
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"File processing failed: {e}")
    finally:
        try:
            if os.path.exists(temp_path):
                os.remove(temp_path)
        except Exception:
            # Best-effort cleanup
            pass

# uvicorn main:app --reload --port 5001

# from fastapi import FastAPI, Request
# from pydantic import BaseModel
# from transformers import pipeline

# app = FastAPI()

# # Load summarization pipeline once at startup
# summarizer = pipeline("summarization", model="ahmed191/TextSummarizer")

# class TextInput(BaseModel):
#     text: str

# @app.post("/api/summarize")
# async def summarize(input: TextInput):
#     if not input.text.strip():
#         return {"error": "Text is required"}
#     result = summarizer(input.text, max_length=120, min_length=30)
#     return {"summary": result[0]["summary_text"]}
