from transformers import T5ForConditionalGeneration, T5TokenizerFast
from newspaper import Article
import torch
import pdfplumber
import re
import os
import html

# Model path (existing)
MODEL_PATH = "ahmed191/TextSummarizer"

# Load tokenizer and model
tokenizer = T5TokenizerFast.from_pretrained(MODEL_PATH)
model = T5ForConditionalGeneration.from_pretrained(MODEL_PATH)
model.eval()

# Device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = model.to(device)


def _clamp(n: int, low: int, high: int) -> int:
    return max(low, min(high, int(n)))


_PCT_TARGET = {"short": 0.20, "medium": 0.30, "long": 0.45}


def _clean_extracted_text(text: str) -> str:
    """Best-effort cleanup for PDF/URL extracted text.

    This removes common extraction artifacts (HTML entities, garbage symbol runs,
    repeated tokens like "root root root", and lines with extremely low letter ratio).
    """
    if not text:
        return ""

    # Normalize entities and whitespace
    text = html.unescape(text)
    text = text.replace("\x00", " ")

    # Strip obvious entity-like leftovers (often appear malformed after copy/paste)
    text = re.sub(r"&#\d{1,6};?", " ", text)
    text = re.sub(r"&[a-zA-Z]{2,10};", " ", text)

    # Remove common OCR/artifact runs (quotes, parentheses, slashes, punctuation floods)
    text = re.sub(r"[\"']{3,}", " ", text)
    text = re.sub(r"[()/\\]{4,}", " ", text)
    text = re.sub(r"[.]{4,}", "... ", text)
    text = re.sub(r"[-]{4,}", " - ", text)

    # Remove long sequences of isolated single-letter tokens: "s s s s ..."
    text = re.sub(r"\b[a-zA-Z]\b(?:\s+\b[a-zA-Z]\b){6,}", " ", text)

    # Remove long runs of non-word symbols
    text = re.sub(r"[^\w\s]{6,}", " ", text)

    # Collapse repeated words (e.g. root root root root)
    text = re.sub(r"\b(\w{2,})\b(?:\s+\1\b){3,}", r"\1", text, flags=re.IGNORECASE)

    # Filter out garbage lines based on character makeup
    cleaned_lines: list[str] = []
    for line in text.splitlines():
        s = line.strip()
        if not s:
            continue
        if len(s) < 10:
            continue
        letters = sum(ch.isalpha() for ch in s)
        alnum = sum(ch.isalnum() for ch in s)
        # Keep lines that look like language; drop lines that are mostly symbols/numbers.
        if letters / max(1, len(s)) < 0.20 and alnum / max(1, len(s)) < 0.35:
            continue
        cleaned_lines.append(s)

    text = "\n".join(cleaned_lines)

    # Final whitespace cleanup
    text = re.sub(r"\s+", " ", text).strip()
    return text


def _clean_summary_output(text: str) -> str:
    """Cleanup for model output.

    Models sometimes echo artifacts (especially when the input was noisy). This makes
    the output readable without changing the meaning.
    """
    if not text:
        return ""

    text = html.unescape(text)
    text = text.replace("\x00", " ")
    text = re.sub(r"\s+", " ", text).strip()

    # Collapse repeated punctuation/quotes
    text = re.sub(r"[\"']{3,}", "\"", text)
    text = re.sub(r"([.!?])\1{2,}", r"\1", text)
    text = re.sub(r"\b(\w{2,})\b(?:\s+\1\b){3,}", r"\1", text, flags=re.IGNORECASE)
    text = re.sub(r"\s+([,.;:!?])", r"\1", text)
    
    # Only remove severe garbage: lines that are mostly symbols
    lines = text.split('\n')
    clean_lines = []
    for line in lines:
        s = line.strip()
        if not s:
            continue
        letters = sum(c.isalpha() for c in s)
        symbols = sum(not c.isalnum() and not c.isspace() for c in s)
        # Keep if reasonable letter content (>40% letters) or short with some letters
        if len(s) > 15 and letters / len(s) < 0.25:
            continue  # Skip pure garbage lines
        clean_lines.append(line)
    
    text = '\n'.join(clean_lines)
    return text.strip()


def _length_budgets(length_label: str, original_input_tokens: int) -> tuple[int, int]:
    """Return (min_new_tokens, max_new_tokens) based on % of ORIGINAL input.

    Notes:
    - HuggingFace generation treats max_new_tokens as an upper bound; the model can
      stop early at EOS. A strong min_new_tokens reduces that.
    - We clamp to keep runtime reasonable.
    """
    length_label = length_label if length_label in ("short", "medium", "long") else "medium"
    original_input_tokens = max(1, int(original_input_tokens))
    pct = _PCT_TARGET[length_label]

    desired = max(40, int(original_input_tokens * pct))

    # Safety clamps: allow long outputs to be fairly large, but not unbounded.
    if length_label == "short":
        max_new = _clamp(desired, 40, 220)
    elif length_label == "medium":
        max_new = _clamp(desired, 80, 420)
    else:
        max_new = _clamp(desired, 150, 900)

    # Set reasonable min to ensure complete thoughts, but not so high it forces hallucination
    min_new = _clamp(int(max_new * 0.55), 40, max_new)
    return min_new, max_new


def _generate_continuations(
    base_prompt: str,
    length_label: str,
    desired_new_tokens: int,
    min_new_tokens: int,
    max_rounds: int = 4,
) -> str:
    """Generate up to desired_new_tokens by continuing if the model stops early."""
    parts: list[str] = []
    total_est = 0

    # First pass
    remaining = max(1, desired_new_tokens - total_est)
    part = _generate_from_prompt(base_prompt, remaining, min(min_new_tokens, remaining), length_label)
    parts.append(part)
    total_est = _count_tokens("\n".join(parts))

    rounds = 1
    while total_est < int(desired_new_tokens * 0.92) and rounds < max_rounds:
        # Keep only the tail of the already-generated text for continuity.
        current = "\n".join(parts)
        tail_tokens = 180
        tail = tokenizer.decode(tokenizer.encode(current)[-tail_tokens:], skip_special_tokens=True)

        followup_prompt = (
            base_prompt
            + "\n\nCurrent summary (continue from here without repeating):\n"
            + tail
            + "\n\nContinue:" 
        )
        remaining = max(1, desired_new_tokens - total_est)
        # For continuation chunks, require a smaller minimum.
        cont_min = _clamp(int(remaining * 0.55), 30, remaining)
        cont = _generate_from_prompt(followup_prompt, remaining, cont_min, length_label)
        parts.append(cont)
        total_est = _count_tokens("\n".join(parts))
        rounds += 1

    return "\n".join(parts).strip()


def _count_tokens(text: str) -> int:
    try:
        return len(tokenizer.encode(text))
    except Exception:
        return max(1, int(len(text.split()) / 0.75))


def _split_sentences(text: str):
    # keep sentences using simple punctuation split
    s = re.split(r'(?<=[.!?;:\n])\s+', text)
    return [seg.strip() for seg in s if seg and seg.strip()]


def _make_prompt(text: str, length_label: str, bullet_points: bool):
    if bullet_points:
        if length_label == "short":
            return "Summarize in 3 concise bullet points:\n" + text
        elif length_label == "long":
            return "Summarize in 6-8 bullet points with short explanations:\n" + text
        else:
            return "Summarize in 4-5 bullet points:\n" + text
    else:
        if length_label == "short":
            return "Summarize in 2-3 short sentences:\n" + text
        elif length_label == "long":
            return "Provide a detailed summary covering main arguments and examples (several short paragraphs):\n" + text
        else:
            return "Summarize in a clear paragraph (3-6 sentences):\n" + text


def _generate_from_prompt(prompt: str, target_tokens: int, min_len: int, length_label: str):
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=512).to(device)

    # Speed-oriented decoding settings.
    # Beam search is high quality but slow; on CPU it becomes painfully slow.
    if length_label == "long":
        num_beams = 1
        do_sample = True
        top_p = 0.92
        temperature = 0.7
        no_repeat = 3
    else:
        num_beams = 2
        do_sample = False
        top_p = None
        temperature = None
        no_repeat = 3

    gen_kwargs = {
        "num_beams": num_beams,
        "no_repeat_ngram_size": no_repeat,
        "repetition_penalty": 1.12,
        "max_new_tokens": target_tokens,
        "early_stopping": False,
        "do_sample": do_sample,
    }

    if do_sample:
        gen_kwargs.update({"top_p": top_p, "temperature": temperature})

    if length_label == "short":
        gen_kwargs["length_penalty"] = 1.6
    elif length_label == "long":
        gen_kwargs["length_penalty"] = 0.8
    else:
        gen_kwargs["length_penalty"] = 1.0

    # Prefer min_new_tokens when available (newer transformers). Fall back to min_length.
    with torch.inference_mode():
        try:
            out_ids = model.generate(inputs["input_ids"], min_new_tokens=min_len, **gen_kwargs)
        except TypeError:
            out_ids = model.generate(inputs["input_ids"], min_length=min_len, **gen_kwargs)
    return tokenizer.decode(out_ids[0], skip_special_tokens=True)


def _chunk_text_by_tokens(text: str, chunk_size: int = 480, overlap: int = 64):
    sentences = _split_sentences(text)
    chunks = []
    cur = []
    cur_tokens = 0
    for s in sentences:
        t = _count_tokens(s)
        # if single sentence exceeds chunk_size, force include (will be truncated by tokenizer later)
        if cur_tokens + t > chunk_size and cur:
            chunks.append(" ".join(cur))
            # start next chunk with overlap from previous
            # keep last sentences to produce overlap
            overlap_tokens = 0
            overlap_sentences = []
            for prev in reversed(cur):
                pt = _count_tokens(prev)
                if overlap_tokens + pt > overlap:
                    break
                overlap_sentences.insert(0, prev)
                overlap_tokens += pt
            cur = overlap_sentences + [s]
            cur_tokens = overlap_tokens + t
        else:
            cur.append(s)
            cur_tokens += t
    if cur:
        chunks.append(" ".join(cur))
    return chunks


def _compress_to_model_input(text: str, max_input_tokens: int = 512, max_rounds: int = 3) -> str:
    """
    T5 models used here effectively cap input at ~512 tokens.
    If text is longer, we compress it by chunk-summarizing and joining until it fits.
    """
    if not text or not text.strip():
        return ""

    cur = text
    for _ in range(max_rounds):
        if _count_tokens(cur) <= max_input_tokens:
            return cur

        # Chunk + summarize each chunk to a compact medium summary
        chunks = _chunk_text_by_tokens(cur, chunk_size=480, overlap=64)
        compressed_parts = []
        for ch in chunks:
            ch_tokens = _count_tokens(ch)
            min_len, target_tokens = _length_budgets("short", ch_tokens)
            prompt = _make_prompt(ch, "medium", False)
            compressed_parts.append(_generate_from_prompt(prompt, target_tokens, min_len, "medium"))

        cur = "\n\n".join(compressed_parts)

    return cur


def summarize_text(text: str, length: str = "medium", bullet_points: bool = False):
    """
    Hierarchical summarization pipeline:
    - If input <=512 tokens: summarize directly guided by `length` (short/medium/long)
    - If input >512 tokens: split into overlapping chunks, summarize each chunk,
      then synthesize the chunk summaries into a final summary of requested `length`.

    Percent budgets used (for single-pass inputs): short=18%, medium=30%, long=50%.
    Chunk parameters: chunk_size=480 tokens, overlap=64 tokens.
    """
    if not text or not text.strip():
        return ""

    # Clean up extraction artifacts (helps prevent garbage tokens from poisoning prompts).
    text = _clean_extracted_text(text)
    if not text:
        return ""

    length = length if length in ("short", "medium", "long") else "medium"

    # Estimate input tokens and if small enough, do single pass
    input_tokens = _count_tokens(text)
    print(f"[summarizer] input_tokens_est={input_tokens} requested_length={length}")

    if input_tokens <= 512:
        min_len, target_tokens = _length_budgets(length, input_tokens)
        prompt = _make_prompt(text, length, bullet_points)
        summary = _generate_from_prompt(prompt, target_tokens, min_len, length)
        print(
            f"[summarizer] single_pass generated_tokens~{_count_tokens(summary)} "
            f"min_new={min_len} max_new={target_tokens}"
        )
        return _clean_summary_output(summary)

    # For larger inputs: chunk + summarize.
    chunk_size = 480
    overlap = 64
    chunks = _chunk_text_by_tokens(text, chunk_size=chunk_size, overlap=overlap)
    print(f"[summarizer] split into {len(chunks)} chunks (chunk_tokens~{chunk_size} overlap={overlap})")

    # Chunk summaries should preserve enough detail, especially for long.
    chunk_length = "medium" if length in ("medium", "long") else "short"
    chunk_summaries = []
    for i, ch in enumerate(chunks, 1):
        ch_tokens = _count_tokens(ch)
        # Per-chunk budgets are relative to the chunk size.
        ch_min, ch_target = _length_budgets(chunk_length, ch_tokens)
        # If user asked for bullet points, keep them for long outputs too.
        prompt = _make_prompt(ch, chunk_length, bullet_points)
        print(
            f"[summarizer] summarizing chunk {i}/{len(chunks)} tokens={ch_tokens} "
            f"min_new={ch_min} max_new={ch_target}"
        )
        cs = _generate_from_prompt(prompt, ch_target, ch_min, chunk_length)
        chunk_summaries.append(cs)

    # Combine chunk summaries preserving order
    combined = "\n\n".join(chunk_summaries)
    combined_tokens = _count_tokens(combined)
    print(f"[summarizer] combined chunk summaries tokens={combined_tokens}")

    # For long summaries, returning the combined chunk summaries is vastly faster than
    # doing an additional long-form rewrite pass (which can take minutes on CPU).
    # The chunk summaries are already in-order and (after cleaning) usually coherent.
    if length == "long":
        return _clean_summary_output(combined)

    # Ensure the final synthesis step can actually see all content.
    # If combined summaries exceed model input capacity, compress them first.
    if combined_tokens > 512:
        print("[summarizer] combined summaries exceed model input; compressing")
        combined = _compress_to_model_input(combined, max_input_tokens=512, max_rounds=3)
        combined_tokens = _count_tokens(combined)
        print(f"[summarizer] compressed combined tokens={combined_tokens}")

    # Short/medium: do a fast polishing pass over the combined chunk summaries.
    final_min, final_target = _length_budgets(length, input_tokens)
    final_prompt = _make_prompt(combined, length, bullet_points)
    print(f"[summarizer] final synthesis max_new={final_target} min_new={final_min}")
    final = _generate_from_prompt(final_prompt, final_target, final_min, length)
    generated_tokens = _count_tokens(final)
    print(f"[summarizer] final_generated_tokens~{generated_tokens} (target~{final_target})")
    return _clean_summary_output(final)


def summarize_url(url: str, length: str = "medium", bullet_points: bool = False):
    try:
        article = Article(url)
        article.download()
        article.parse()
        if not article.text or not article.text.strip():
            raise ValueError("No readable text found at the provided URL")
        return summarize_text(_clean_extracted_text(article.text), length=length, bullet_points=bullet_points)
    except ValueError:
        raise
    except Exception as e:
        raise RuntimeError(f"Failed to summarize URL: {e}")


def summarize_pdf(file_path: str, length: str = "medium", bullet_points: bool = False):
    try:
        text = ""
        with pdfplumber.open(file_path) as pdf:
            for page in pdf.pages:
                page_text = page.extract_text()
                if page_text:
                    text += page_text + "\n"
        text = _clean_extracted_text(text)
        if not text or not text.strip():
            raise ValueError("PDF contains no readable text")
        return summarize_text(text, length=length, bullet_points=bullet_points)
    except ValueError:
        raise
    except Exception as e:
        raise RuntimeError(f"Error reading PDF: {e}")
