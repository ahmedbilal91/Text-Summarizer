from transformers import T5ForConditionalGeneration, T5TokenizerFast
from newspaper import Article
import torch
import pdfplumber
import re
import html

# Model path
MODEL_PATH = "ahmed191/TextSummarizer"

# Load tokenizer and model
tokenizer = T5TokenizerFast.from_pretrained(MODEL_PATH)
model = T5ForConditionalGeneration.from_pretrained(MODEL_PATH)
model.eval()

# Device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = model.to(device)


# ============================================================================
# SIMPLE, PREDICTABLE LENGTH BUDGETS (fixed values work better than percentages)
# ============================================================================

LENGTH_CONFIG = {
    "short": {
        "min_tokens": 50,
        "max_tokens": 150,
        "min_new_tokens": 45,
        "max_new_tokens": 140,
    },
    "medium": {
        "min_tokens": 120,
        "max_tokens": 300,
        "min_new_tokens": 100,
        "max_new_tokens": 280,
    },
    "long": {
        "min_tokens": 250,
        "max_tokens": 600,
        "min_new_tokens": 200,
        "max_new_tokens": 550,
    },
}


def _count_tokens(text: str) -> int:
    """Count tokens in text."""
    try:
        return len(tokenizer.encode(text, add_special_tokens=False))
    except Exception:
        # Fallback estimation
        return max(1, int(len(text.split()) * 1.3))


def _ensure_valid_text(text: str) -> None:
    """Raise a ValueError if text is too short or nonsensical."""
    t = (text or "").strip()
    if not t:
        raise ValueError("No readable text found")
    if len(t) < 50:
        raise ValueError("Text must be at least 50 characters long")
    if not re.search(r"[a-zA-Z0-9]", t):
        raise ValueError("Text must contain meaningful content (letters or numbers)")
    words = re.findall(r"\b\w+\b", t)
    if len(words) < 10:
        raise ValueError("Not enough words to summarize")
    vowel_words = [w for w in words if re.search(r"[aeiouAEIOU]", w)]
    if len(words) and (len(vowel_words) / len(words)) < 0.6:
        raise ValueError("Text appears nonsensical; please provide clearer content")


# ============================================================================
# INPUT CLEANING (removes extraction artifacts only)
# ============================================================================

def _clean_input(text: str) -> str:
    """Clean extracted text from PDFs/URLs (removes artifacts, keeps content)."""
    if not text:
        return ""
    
    # Decode HTML entities
    text = html.unescape(text)
    
    # Remove null bytes and control characters
    text = re.sub(r'[\x00-\x08\x0b-\x0c\x0e-\x1f]', ' ', text)
    
    # Remove HTML entity remnants
    text = re.sub(r'&#\d{1,6};?', ' ', text)
    text = re.sub(r'&[a-zA-Z]{2,10};', ' ', text)
    
    # Remove excessive repeated punctuation (more than 3 in a row)
    text = re.sub(r'([.!?"\'])\1{3,}', r'\1\1', text)
    text = re.sub(r'[-_=]{5,}', ' ', text)
    
    # Remove lines that are clearly garbage (>70% non-alphanumeric)
    lines = []
    for line in text.split('\n'):
        line = line.strip()
        if not line or len(line) < 10:
            continue
        alnum_count = sum(c.isalnum() or c.isspace() for c in line)
        if alnum_count / len(line) > 0.3:  # Keep if at least 30% is content
            lines.append(line)
    
    text = '\n'.join(lines)
    
    # Normalize whitespace
    text = re.sub(r'\s+', ' ', text)
    
    return text.strip()


# ============================================================================
# OUTPUT PROCESSING (ensures proper sentence completion)
# ============================================================================

def _ensure_complete_sentence(text: str) -> str:
    """Ensure summary ends with proper sentence termination."""
    if not text:
        return ""
    
    text = text.strip()
    
    # If already ends with sentence-ending punctuation, we're good
    if text and text[-1] in '.!?':
        return text
    
    # Find the last sentence-ending punctuation
    last_period = text.rfind('.')
    last_exclaim = text.rfind('!')
    last_question = text.rfind('?')
    
    last_sentence_end = max(last_period, last_exclaim, last_question)
    
    # If we found a sentence ending, cut there
    if last_sentence_end > len(text) * 0.5:  # Only if it's in the latter half
        return text[:last_sentence_end + 1].strip()
    
    # Otherwise, try to add a period if the text looks complete
    # (ends with a word, not mid-word)
    if text and (text[-1].isalnum() or text[-1] in ',;:)'):
        # Check if the last few words look like a complete thought
        words = text.split()
        if len(words) >= 3:
            return text + '.'
    
    return text


def _clean_output(text: str) -> str:
    """Clean model output and ensure proper completion."""
    if not text:
        return ""
    
    # Basic cleanup
    text = html.unescape(text)
    text = re.sub(r'\s+', ' ', text)
    
    # Fix spacing around punctuation
    text = re.sub(r'\s+([.,!?;:])', r'\1', text)
    text = re.sub(r'([.,!?;:])\s*([.,!?;:])', r'\1', text)
    
    # Remove severe repetition (same word 4+ times in a row)
    text = re.sub(r'\b(\w+)(\s+\1){3,}\b', r'\1', text, flags=re.IGNORECASE)
    
    # Ensure complete sentences
    text = _ensure_complete_sentence(text)
    
    return text.strip()


# ============================================================================
# PROMPT GENERATION
# ============================================================================

def _create_prompt(text: str, length: str) -> str:
    """Create appropriate prompt based on length."""
    if length == "short":
        instruction = "Summarize the following text in 2-3 concise sentences:"
    elif length == "long":
        instruction = "Provide a comprehensive summary of the following text in several detailed paragraphs:"
    else:  # medium
        instruction = "Summarize the following text in a clear paragraph:"
    
    return f"{instruction}\n\n{text}"


# ============================================================================
# CORE GENERATION
# ============================================================================

def _generate_summary(text: str, length: str) -> str:
    """Generate summary with optimized parameters."""
    config = LENGTH_CONFIG.get(length, LENGTH_CONFIG["medium"])
    
    # Create prompt
    prompt = _create_prompt(text, length)
    
    # Tokenize (model max is 512 tokens for input)
    inputs = tokenizer(
        prompt,
        max_length=512,
        truncation=True,
        return_tensors="pt"
    ).to(device)
    
    # Generation parameters optimized for quality and speed
    gen_params = {
        "max_new_tokens": config["max_new_tokens"],
        "min_new_tokens": config["min_new_tokens"],
        "num_beams": 4,  # Balance quality and speed
        "length_penalty": 1.0 if length == "medium" else (1.2 if length == "short" else 0.9),
        "no_repeat_ngram_size": 3,
        "repetition_penalty": 1.1,
        "early_stopping": True,
        "do_sample": False,  # Deterministic for consistency
    }
    
    # Generate
    with torch.inference_mode():
        try:
            output_ids = model.generate(
                inputs["input_ids"],
                **gen_params
            )
        except TypeError:
            # Fallback if min_new_tokens not supported
            gen_params.pop("min_new_tokens")
            gen_params["min_length"] = config["min_tokens"]
            output_ids = model.generate(
                inputs["input_ids"],
                **gen_params
            )
    
    # Decode
    summary = tokenizer.decode(output_ids[0], skip_special_tokens=True)
    
    return summary


# ============================================================================
# CHUNKING FOR LONG TEXTS
# ============================================================================

def _split_into_sentences(text: str) -> list:
    """Split text into sentences."""
    # Simple sentence splitter
    sentences = re.split(r'(?<=[.!?])\s+', text)
    return [s.strip() for s in sentences if s.strip()]


def _chunk_text(text: str, max_chunk_tokens: int = 400) -> list:
    """Split text into overlapping chunks for processing."""
    sentences = _split_into_sentences(text)
    chunks = []
    current_chunk = []
    current_tokens = 0
    
    for sentence in sentences:
        sentence_tokens = _count_tokens(sentence)
        
        # If adding this sentence exceeds limit and we have content, save chunk
        if current_tokens + sentence_tokens > max_chunk_tokens and current_chunk:
            chunks.append(' '.join(current_chunk))
            # Keep last 2 sentences for context overlap
            overlap = current_chunk[-2:] if len(current_chunk) >= 2 else current_chunk[-1:]
            current_chunk = overlap + [sentence]
            current_tokens = sum(_count_tokens(s) for s in current_chunk)
        else:
            current_chunk.append(sentence)
            current_tokens += sentence_tokens
    
    # Add remaining chunk
    if current_chunk:
        chunks.append(' '.join(current_chunk))
    
    return chunks


# ============================================================================
# MAIN SUMMARIZATION FUNCTION
# ============================================================================

def summarize_text(text: str, length: str = "medium") -> str:
    """
    Main summarization function with hierarchical approach for long texts.
    
    Strategy:
    1. Clean input text
    2. If text fits in model context (≤400 tokens): generate directly
    3. If text is long: chunk → summarize each → combine and re-summarize
    4. Clean and ensure proper output format
    """
    if not text or not text.strip():
        return ""
    
    # Validate length parameter
    length = length if length in ("short", "medium", "long") else "medium"
    
    # Clean input
    text = _clean_input(text)
    if not text:
        return ""
    
    # Count tokens
    input_tokens = _count_tokens(text)
    print(f"[summarizer] Input: {input_tokens} tokens | Requested: {length}")
    
    # STRATEGY 1: Direct summarization for texts that fit in context
    if input_tokens <= 400:
        summary = _generate_summary(text, length)
        summary = _clean_output(summary)
        output_tokens = _count_tokens(summary)
        print(f"[summarizer] Output: {output_tokens} tokens (direct)")
        return summary
    
    # STRATEGY 2: Chunk-based summarization for long texts
    print(f"[summarizer] Text too long, using chunking approach")
    chunks = _chunk_text(text, max_chunk_tokens=400)
    print(f"[summarizer] Created {len(chunks)} chunks")
    
    # Summarize each chunk (use medium length for chunk summaries)
    chunk_summaries = []
    for i, chunk in enumerate(chunks, 1):
        chunk_tokens = _count_tokens(chunk)
        print(f"[summarizer] Processing chunk {i}/{len(chunks)} ({chunk_tokens} tokens)")
        chunk_summary = _generate_summary(chunk, "medium")
        chunk_summaries.append(_clean_output(chunk_summary))
    
    # Combine chunk summaries
    combined = " ".join(chunk_summaries)
    combined_tokens = _count_tokens(combined)
    print(f"[summarizer] Combined chunks: {combined_tokens} tokens")
    
    # If user requested "long", return the combined chunk summaries directly
    if length == "long":
        # Just clean and format the combined summaries
        final = _clean_output(combined)
        output_tokens = _count_tokens(final)
        print(f"[summarizer] Output: {output_tokens} tokens (long, combined)")
        return final
    
    # For short/medium: do final synthesis pass if combined summaries fit
    if combined_tokens <= 400:
        final = _generate_summary(combined, length)
        final = _clean_output(final)
        output_tokens = _count_tokens(final)
        print(f"[summarizer] Output: {output_tokens} tokens (synthesized)")
        return final
    
    # If still too long, re-chunk and try again (rare case)
    print(f"[summarizer] Combined still too long, re-chunking")
    final_chunks = _chunk_text(combined, max_chunk_tokens=400)
    final_summaries = []
    for chunk in final_chunks:
        summary = _generate_summary(chunk, length)
        final_summaries.append(_clean_output(summary))
    
    result = " ".join(final_summaries)
    result = _clean_output(result)
    output_tokens = _count_tokens(result)
    print(f"[summarizer] Output: {output_tokens} tokens (re-chunked)")
    return result


# ============================================================================
# URL AND PDF SUPPORT
# ============================================================================

def summarize_url(url: str, length: str = "medium") -> str:
    """Extract and summarize text from URL."""
    try:
        article = Article(url)
        article.download()
        article.parse()
        text = article.text or ""
        _ensure_valid_text(text)
        return summarize_text(text, length=length)
    
    except ValueError:
        raise
    except Exception as e:
        error_str = str(e).lower()
        # Handle common URL errors with user-friendly messages
        if "failed to resolve" in error_str or "nameresolutionerror" in error_str or "getaddrinfo failed" in error_str:
            raise ValueError("Invalid URL or domain does not exist. Please check the URL and try again.")
        elif "connectionerror" in error_str or "connection" in error_str:
            raise ValueError("Could not connect to the URL. Please check your internet connection or try a different URL.")
        elif "timeout" in error_str:
            raise ValueError("The URL took too long to respond. Please try again or use a different URL.")
        elif "ssl" in error_str or "certificate" in error_str:
            raise ValueError("Security certificate error. The website may not be secure or accessible.")
        elif "403" in error_str or "forbidden" in error_str:
            raise ValueError("Access forbidden. The website is blocking automated access.")
        elif "404" in error_str or "not found" in error_str:
            raise ValueError("The webpage was not found (404). Please check the URL.")
        elif "timed out" in error_str:
            raise ValueError("Connection timed out. The website may be down or unreachable.")
        else:
            raise ValueError(f"Could not access the URL. Please verify the URL is correct and the webpage is accessible.")


def summarize_pdf(file_path: str, length: str = "medium") -> str:
    """Extract and summarize text from PDF."""
    try:
        text_parts = []
        
        with pdfplumber.open(file_path) as pdf:
            for page in pdf.pages:
                page_text = page.extract_text()
                if page_text:
                    text_parts.append(page_text)
        
        full_text = "\n".join(text_parts)
        _ensure_valid_text(full_text)
        return summarize_text(full_text, length=length)
    
    except ValueError:
        raise
    except Exception as e:
        raise RuntimeError(f"Failed to process PDF: {e}")
