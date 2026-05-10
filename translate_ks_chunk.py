#!/usr/bin/env python3
"""
translate_ks.py — Translates Japanese text in .ks (KiriKiri script) files to English.
Uses a local Sugoi V4 API server (http://localhost:8000/translate).

API calls: 1 per chunk of strings per file (chunk size = CHUNK_SIZE).
All translatable strings are batched, sent in chunks, and stitched back into the file.

Setup:
    1. Start your Sugoi API server:  python sugoi_api_server.py
    2. Place .ks files in an `input/` folder next to this script.
    3. pip install requests
    4. python translate_ks.py

Output is written to an `output/` folder next to this script in the same encoding as the source (typically CP932 for KiriKiri games).
"""

import re
import os
import sys
import time
import math
import concurrent.futures
from pathlib import Path

import requests  # pip install requests

# ── Config ────────────────────────────────────────────────────────────────────

SUGOI_URL       = os.environ.get("SUGOI_URL", "http://localhost:8000/translate")
MAX_WORKERS     = 2    # files translated concurrently (reduced to avoid OOM on Sugoi server)
CHUNK_SIZE      = 100  # max strings per API call — keeps Sugoi from running OOM on large files
MAX_RETRIES     = 4    # retries on timeout / server error
RETRY_DELAY     = 3    # base seconds between retries (doubles each attempt)
REQUEST_TIMEOUT = 300  # seconds to wait for a single API response (increased for large chunks)

SCRIPT_DIR = Path(__file__).parent
INPUT_DIR  = SCRIPT_DIR / "input"
OUTPUT_DIR = SCRIPT_DIR / "output"

# ── Encoding detection ────────────────────────────────────────────────────────

ENCODINGS_TO_TRY = ["utf-8-sig", "utf-8", "cp932", "shift_jis", "shift_jis_2004"]

def read_ks_file(path: Path) -> tuple[str, str]:
    for enc in ENCODINGS_TO_TRY:
        try:
            return path.read_text(encoding=enc), enc
        except (UnicodeDecodeError, LookupError):
            continue
    raise ValueError(f"Could not decode {path} with any known encoding.")

# ── Regex patterns ────────────────────────────────────────────────────────────

# Matches [「]...text...[」] — KiriKiri tag-style dialogue delimiters.
# Inner content may only contain [r] line-break tags and plain text.
# Stops at any other tag (e.g. [system_menu]) to prevent swallowing engine tags.
DIALOGUE_RE = re.compile(
    r'(\[「\])'           # opening tag
    r'((?:'
      r'(?!\[「\])'       # not a new opening
      r'(?!\[」\])'       # not the closing tag
      r'(?:\[r\]|[^\[])'  # either [r] OR any non-[ character
    r')*?)'
    r'(\[」\])',           # closing tag
    re.DOTALL
)
COMMENT_RE  = re.compile(r'^\s*;')
LABEL_RE    = re.compile(r'^\s*\*')
TAG_RE      = re.compile(r'\[[^\]]*\]')

# ── CP932 sanitization ───────────────────────────────────────────────────────

# Characters Sugoi may produce that CP932 can't encode — map to safe ASCII equivalents
_UNICODE_FIXUPS = str.maketrans({
    '\u2018': "'",  # left single quote
    '\u2019': "'",  # right single quote
    '\u201c': '"',  # left double quote
    '\u201d': '"',  # right double quote
    '\u2013': '-',  # en dash
    '\u2014': '--', # em dash
    '\u2026': '...', # ellipsis
})

def sanitize_for_cp932(text: str) -> str:
    """Replace common Unicode chars that can't encode to CP932."""
    return text.translate(_UNICODE_FIXUPS)

# ── String extraction & reconstruction (whole-file approach) ─────────────────
#
# Strategy: work on the full file content as one string so that multi-line
# [「]...[r]\nline2[」] dialogue blocks are matched correctly.
# We replace each translatable span with a placeholder, translate all spans,
# then substitute translations back.

PLACEHOLDER_PREFIX = "\x00TRANS"   # safe sentinel unlikely to appear in KAG scripts

def is_skip_line(raw: str) -> bool:
    stripped = raw.strip()
    if not stripped:
        return True
    if COMMENT_RE.match(stripped):
        return True
    if LABEL_RE.match(stripped):
        return True
    return TAG_RE.sub('', stripped).strip() == ''

def extract_and_replace(file_content: str) -> tuple[str, list[str]]:
    """
    Find every translatable span in the full file content.
    Replace each with a numbered placeholder.
    Returns (content_with_placeholders, list_of_original_strings).
    """
    strings = []
    result = file_content

    # ── Pass 1: dialogue blocks [「]...[」] (may span lines via [r]) ──
    def dialogue_replacer(m):
        inner = m.group(2)
        strings.append(inner)
        ph = f"{PLACEHOLDER_PREFIX}{len(strings)-1}END"
        return m.group(1) + ph + m.group(3)

    result = DIALOGUE_RE.sub(dialogue_replacer, result)

    # ── Pass 2: narration lines (non-tag text outside dialogue) ──
    output_lines = []
    for line in result.splitlines(keepends=True):
        raw = line.rstrip('\n').rstrip('\r')
        ending = line[len(raw):]

        if is_skip_line(raw):
            output_lines.append(line)
            continue

        # Skip lines that already contain only placeholders + tags
        if PLACEHOLDER_PREFIX in raw:
            output_lines.append(line)
            continue

        # Narration: replace each non-tag text segment with a placeholder
        parts = re.split(r'(\[[^\]]*\])', raw)
        new_parts = []
        for part in parts:
            if re.fullmatch(r'\[[^\]]*\]', part):
                new_parts.append(part)
            elif part.strip():
                strings.append(part)
                new_parts.append(f"{PLACEHOLDER_PREFIX}{len(strings)-1}END")
            else:
                new_parts.append(part)
        output_lines.append(''.join(new_parts) + ending)

    return ''.join(output_lines), strings


def substitute_translations(content_with_placeholders: str, translations: list[str]) -> str:
    """Replace all placeholders with their translations."""
    result = content_with_placeholders
    for i, t in enumerate(translations):
        result = result.replace(f"{PLACEHOLDER_PREFIX}{i}END", t)
    return result

# ── Sugoi API call (single chunk) ─────────────────────────────────────────────

def _translate_chunk(chunk: list[str], file_label: str, chunk_idx: int, total_chunks: int) -> list[str]:
    """
    Send one chunk of strings to Sugoi. Retries with exponential backoff.
    Returns translated list of same length, or original strings on total failure.
    """
    label = f"{file_label} chunk {chunk_idx+1}/{total_chunks}"
    payload = {
        "text": chunk,
        "from_lang": "JPN",
        "to_lang": "ENG",
    }
    delay = RETRY_DELAY

    for attempt in range(1, MAX_RETRIES + 1):
        try:
            resp = requests.post(SUGOI_URL, json=payload, timeout=REQUEST_TIMEOUT)
            resp.raise_for_status()
            data = resp.json()
            translations = data.get("translations", [])

            if len(translations) != len(chunk):
                raise ValueError(
                    f"Expected {len(chunk)} translations, got {len(translations)}"
                )
            return [sanitize_for_cp932(t) for t in translations]

        except Exception as e:
            if attempt < MAX_RETRIES:
                print(f"  ⚠  {label}: {e} — retry {attempt}/{MAX_RETRIES} in {delay}s…")
                time.sleep(delay)
                delay *= 2
            else:
                print(f"  ✗  {label}: {e} — all retries failed, keeping originals for this chunk.")

    return chunk[:]   # fall back to untranslated originals for this chunk


def translate_all(strings: list[str], file_label: str) -> list[str]:
    """
    Split strings into chunks of CHUNK_SIZE and translate each chunk sequentially.
    Reassembles results in order. Partial failures fall back per-chunk.
    """
    if not strings:
        return []

    total_chunks = math.ceil(len(strings) / CHUNK_SIZE)
    all_translations: list[str] = []

    for i in range(total_chunks):
        chunk = strings[i * CHUNK_SIZE : (i + 1) * CHUNK_SIZE]
        translated_chunk = _translate_chunk(chunk, file_label, i, total_chunks)
        all_translations.extend(translated_chunk)

    return all_translations

# ── Single-file processing ────────────────────────────────────────────────────

def process_ks_file(input_path: Path, output_path: Path) -> None:
    file_content, enc = read_ks_file(input_path)
    line_count = file_content.count('\n')
    total_chunks = max(1, math.ceil(1 / CHUNK_SIZE))  # placeholder, updated below

    print(f"\n{'─'*64}")
    print(f"  File    : {input_path.name}  (encoding: {enc})")
    print(f"  Lines   : {line_count}")

    # Extract all translatable strings, replacing them with placeholders
    content_with_placeholders, all_strings = extract_and_replace(file_content)
    total_chunks = math.ceil(len(all_strings) / CHUNK_SIZE) if all_strings else 0
    api_calls = total_chunks if total_chunks > 0 else 0

    print(f"  Strings : {len(all_strings)} segments  →  {api_calls} API call(s)  (chunk size: {CHUNK_SIZE})")

    if not all_strings:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(file_content, encoding=enc, errors='replace')
        print(f"  ✓  Nothing to translate. Copied → {output_path}")
        return

    # Chunked API calls
    translations = translate_all(all_strings, input_path.name)

    # Substitute translations back in place of placeholders
    translated_content = substitute_translations(content_with_placeholders, translations)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(translated_content, encoding=enc, errors='replace')
    print(f"  ✓  Saved ({enc}) → {output_path}")

# ── Concurrent file orchestration ─────────────────────────────────────────────

def _file_task(input_path: Path, output_path: Path) -> str:
    try:
        process_ks_file(input_path, output_path)
        return f"✓  {input_path.name}"
    except Exception as e:
        return f"✗  {input_path.name}: {e}"

def check_server() -> None:
    """Fail fast with a clear message if the Sugoi server isn't reachable."""
    try:
        requests.post(
            SUGOI_URL,
            json={"text": "テスト", "from_lang": "JPN", "to_lang": "ENG"},
            timeout=10,
        ).raise_for_status()
    except requests.exceptions.ConnectionError:
        print(f"✗  Cannot reach Sugoi server at {SUGOI_URL}")
        print("   Make sure you started it first:  python sugoi_api_server.py")
        sys.exit(1)
    except Exception as e:
        print(f"✗  Sugoi server error during health check: {e}")
        sys.exit(1)

def main():
    print(f"Sugoi URL   : {SUGOI_URL}")
    print(f"Workers     : {MAX_WORKERS}  (files concurrently)")
    print(f"Chunk size  : {CHUNK_SIZE}  strings per API call")
    print(f"Timeout     : {REQUEST_TIMEOUT}s per call")
    print("Checking server…", end=" ", flush=True)
    check_server()
    print("OK")

    if not INPUT_DIR.exists():
        INPUT_DIR.mkdir(parents=True)
        print(f"\nCreated input folder: {INPUT_DIR}")
        print("Place your .ks files there and re-run.")
        sys.exit(0)

    ks_files = sorted(INPUT_DIR.glob("*.ks")) + sorted(INPUT_DIR.glob("*.KS"))
    seen, unique_files = set(), []
    for p in ks_files:
        if p.name.lower() not in seen:
            seen.add(p.name.lower())
            unique_files.append(p)
    ks_files = unique_files

    if not ks_files:
        print(f"No .ks files found in {INPUT_DIR}")
        sys.exit(0)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print(f"\nFiles       : {len(ks_files)}  ({MAX_WORKERS} concurrent)")
    print(f"Input       : {INPUT_DIR}")
    print(f"Output      : {OUTPUT_DIR}")

    results = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        future_to_name = {
            executor.submit(_file_task, p, OUTPUT_DIR / p.name): p.name
            for p in ks_files
        }
        for future in concurrent.futures.as_completed(future_to_name):
            results.append(future.result())

    print("\n" + "═"*64)
    print("  Summary")
    print("═"*64)
    for r in sorted(results):
        print(" ", r)
    print(f"\nAll done. Output folder: {OUTPUT_DIR}")

if __name__ == "__main__":
    main()
