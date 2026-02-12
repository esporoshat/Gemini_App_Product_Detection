import streamlit as st
import json
import requests
from google.oauth2 import service_account
import google.auth.transport.requests
import pandas as pd
import io
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
import warnings
import base64
import os

# Suppress harmless ScriptRunContext warnings from background threads
warnings.filterwarnings("ignore", message=".*missing ScriptRunContext.*")
warnings.filterwarnings("ignore", category=UserWarning, module="streamlit")

# ===================== CONFIGURATION =====================
# Set these via environment variables or edit the defaults below.

SERVICE_ACCOUNT_FILE = os.getenv("SERVICE_ACCOUNT_FILE", "service_account.json")
PROJECT_ID = os.getenv("PROJECT_ID", "your-gcp-project-id")
LOCATION = os.getenv("LOCATION", "us-central1")
MODEL_ID = os.getenv("MODEL_ID", "gemini-2.0-flash")

# Performance settings
API_TIMEOUT = 120
IMAGE_TIMEOUT = 60
MAX_CONCURRENT_REQUESTS = 5
RATE_LIMIT_DELAY = 0.8
BATCH_SIZE = 8
MAX_RETRIES = 2

# Bulk processing (triggered when URL count >= BULK_THRESHOLD)
BULK_MAX_CONCURRENT = 12
BULK_BATCH_SIZE = 25
BULK_RATE_DELAY = 0.2
BULK_THRESHOLD = 20


# ===================== PROMPT LOADING =====================

def load_prompt_from_file(filename):
    """Load a prompt from a .txt file inside the /prompts directory."""
    try:
        prompt_path = os.path.join(os.path.dirname(__file__), "prompts", filename)
        with open(prompt_path, "r", encoding="utf-8") as f:
            return f.read().strip()
    except FileNotFoundError:
        return None
    except Exception as e:
        st.error(f"Error loading prompt file '{filename}': {e}")
        return None


# Default prompt — loaded from prompts/default_prompt.txt if it exists,
# otherwise falls back to the inline template below.
DEFAULT_PROMPT = load_prompt_from_file("default_prompt.txt") or """
You are a visual media analyst. Carefully examine the provided media (image or video) and extract structured information.

Instructions:
1. Identify all relevant objects, products, or subjects visible in the media.
2. Note any text overlays, captions, or on-screen text.
3. Classify the content type (e.g., advertisement, tutorial, event, etc.).
4. List any topics or themes discussed (in audio or on-screen text).

Return your answer as a single JSON object:
{
  "detected_items": [
    {
      "name": "item name",
      "category": "item category"
    }
  ],
  "on_screen_text": "All visible text in the media.",
  "content_type": "advertisement | tutorial | event | other",
  "topics": ["topic1", "topic2"]
}
"""

# Prompt files mapping — add entries here to support multiple prompt variants.
# Files should live in the /prompts directory.
# Example: {"variant_key": "prompt_filename.txt"}
PROMPT_FILES = {
    "default": "default_prompt.txt",
    # "custom": "custom_prompt.txt",
}


def get_prompt(selected_key=None):
    """Return the prompt for the given key, falling back to DEFAULT_PROMPT."""
    if selected_key and selected_key in PROMPT_FILES:
        prompt = load_prompt_from_file(PROMPT_FILES[selected_key])
        if prompt:
            return prompt
        st.warning(f"Could not load prompt '{selected_key}'. Using default.")
    return DEFAULT_PROMPT


# ===================== STREAMLIT APP SETUP =====================

st.set_page_config(page_title="Media Analyzer", layout="wide")
st.title("Media Analyzer — Powered by Google Gemini AI")

if "results" not in st.session_state:
    st.session_state.results = []
if "csv_file_content" not in st.session_state:
    st.session_state.csv_file_content = None
if "csv_url_column" not in st.session_state:
    st.session_state.csv_url_column = None
if "csv_file_name" not in st.session_state:
    st.session_state.csv_file_name = None


# ===================== AUTHENTICATION =====================

def get_access_token():
    """Obtain a Google Cloud access token from the service account file."""
    try:
        if not os.path.exists(SERVICE_ACCOUNT_FILE):
            st.error(f"Service account file not found: {SERVICE_ACCOUNT_FILE}")
            return None

        credentials = service_account.Credentials.from_service_account_file(
            SERVICE_ACCOUNT_FILE,
            scopes=["https://www.googleapis.com/auth/cloud-platform"],
        )
        if not credentials.valid:
            credentials.refresh(google.auth.transport.requests.Request())
        if not credentials.token:
            st.error("Failed to obtain access token.")
            return None
        return credentials.token

    except Exception as e:
        st.error(f"Error getting access token: {e}")
        return None


# ===================== MEDIA UTILITIES =====================

def detect_media_type(url):
    """Infer MIME type from the URL extension. Defaults to image/jpeg."""
    url_lower = url.lower()

    video_map = {
        ".mp4": "video/mp4",
        ".avi": "video/avi",
        ".mov": "video/quicktime",
        ".wmv": "video/x-ms-wmv",
        ".flv": "video/x-flv",
        ".webm": "video/webm",
        ".mkv": "video/x-matroska",
    }
    image_map = {
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".png": "image/png",
        ".gif": "image/gif",
        ".bmp": "image/bmp",
        ".webp": "image/webp",
    }
    audio_map = {
        ".mp3": "audio/mpeg",
        ".wav": "audio/wav",
        ".aac": "audio/aac",
        ".ogg": "audio/ogg",
        ".flac": "audio/flac",
    }

    for ext, mime in {**video_map, **image_map, **audio_map}.items():
        if ext in url_lower:
            return mime

    return "image/jpeg"  # default fallback


def get_media_category(mime_type):
    """Return a human-readable category string for a MIME type."""
    if mime_type.startswith("video/"):
        return "Video"
    elif mime_type.startswith("image/"):
        return "Image"
    elif mime_type.startswith("audio/"):
        return "Audio"
    return "Unknown"


# ===================== API INTERACTION =====================

def create_media_payload(media_url, prompt, mime_type):
    """
    Build the Vertex AI request payload.
    - Images: downloaded and sent as base64 inline_data (more reliable).
    - Videos/Audio: sent as file_uri (too large to inline).
    """
    if mime_type.startswith("image/"):
        try:
            response = requests.get(media_url, timeout=IMAGE_TIMEOUT, stream=True)
            response.raise_for_status()
            image_data = base64.b64encode(response.content).decode("utf-8")
            return {
                "contents": [{
                    "role": "user",
                    "parts": [
                        {"text": prompt},
                        {"inline_data": {"mime_type": mime_type, "data": image_data}},
                    ],
                }]
            }
        except Exception as e:
            print(f"Warning: image download failed, falling back to file_uri: {e}")

    # Fallback / video / audio
    return {
        "contents": [{
            "role": "user",
            "parts": [
                {"text": prompt},
                {"file_data": {"file_uri": media_url, "mime_type": mime_type}},
            ],
        }]
    }


def analyze_media(media_url, prompt, mime_type):
    """Send a media URL to the Gemini API and return the raw text response."""
    access_token = get_access_token()
    if not access_token:
        return "Error: Failed to get access token"

    endpoint = (
        f"https://{LOCATION}-aiplatform.googleapis.com/v1/projects/{PROJECT_ID}"
        f"/locations/{LOCATION}/publishers/google/models/{MODEL_ID}:generateContent"
    )
    payload = create_media_payload(media_url, prompt, mime_type)
    timeout = IMAGE_TIMEOUT if mime_type.startswith("image/") else API_TIMEOUT

    for attempt in range(MAX_RETRIES + 1):
        try:
            response = requests.post(
                endpoint,
                headers={
                    "Authorization": f"Bearer {access_token}",
                    "Content-Type": "application/json",
                },
                data=json.dumps(payload),
                timeout=timeout,
            )

            if response.status_code == 200:
                data = response.json()
                if data.get("candidates"):
                    return data["candidates"][0]["content"]["parts"][0]["text"]
                return "No response text found"

            # Client errors — no retry
            if 400 <= response.status_code < 500:
                if response.status_code == 400:
                    err = response.text.lower()
                    if any(k in err for k in ["cannot fetch content", "robots.txt", "not accessible", "invalid"]):
                        return (
                            f"Error: URL not accessible (400). "
                            "Ensure the URL is publicly reachable and not blocked by robots.txt or auth. "
                            f"URL: {media_url[:100]}"
                        )
                    return f"Error: Bad Request (400) — {response.text[:300]}"
                if response.status_code == 401:
                    return "Error: Authentication failed (401) — check service account credentials."
                if response.status_code == 403:
                    return "Error: Access forbidden (403) — check API permissions."
                if response.status_code == 429:
                    return "Error: Rate limit exceeded (429) — reduce concurrency or add delay."
                return f"Error: {response.status_code} — {response.text[:300]}"

            # Server errors — retry with backoff
            if attempt < MAX_RETRIES:
                time.sleep(2 ** attempt)
                continue
            return f"Error: {response.status_code} — {response.text[:300]}"

        except requests.exceptions.Timeout:
            if attempt < MAX_RETRIES:
                time.sleep(2 ** attempt)
                continue
            media_label = "image" if mime_type.startswith("image/") else "video"
            return f"Error: Request timed out after {timeout}s for {media_label}."

        except requests.exceptions.ConnectionError as e:
            if attempt < MAX_RETRIES:
                time.sleep(2 ** attempt)
                continue
            return f"Error: Connection failed — {e}"

        except Exception as e:
            if attempt < MAX_RETRIES:
                time.sleep(2 ** attempt)
                continue
            return f"Error: {e}"

    return "Error: Maximum retry attempts exceeded"


# ===================== JSON PARSING =====================

def extract_json_from_response(response_text):
    """
    Attempt to extract a JSON object from the model's response,
    which may be wrapped in markdown code fences or mixed with prose.
    """
    if not response_text:
        return None

    patterns = [
        r"```(?:json)?\s*(\{.*?\})\s*```",       # fenced block
        r"```.*?(\{.*?\}).*?```",                 # loose fenced block
        r"`(\{.*?\})`",                           # inline backtick
        r"^\s*(\{.*?\})\s*",                      # top-level JSON
        r"(\{.*?\})",                             # anywhere
    ]
    for pattern in patterns:
        match = re.search(pattern, response_text, re.DOTALL | re.IGNORECASE)
        if match:
            try:
                return json.loads(match.group(1))
            except json.JSONDecodeError:
                continue

    # Last resort: find the largest JSON-like block
    blocks = re.findall(r"(\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\})", response_text, re.DOTALL)
    for block in blocks:
        try:
            return json.loads(block)
        except json.JSONDecodeError:
            continue

    return None


def flatten_json_response(parsed_result):
    """Recursively flatten a nested JSON dict into a flat key-value dict."""
    if not parsed_result:
        return {}

    def _flatten(d, parent_key="", sep="_"):
        items = {}
        for k, v in d.items():
            new_key = f"{parent_key}{sep}{k}" if parent_key else k
            if v is None:
                items[new_key] = "N/A"
            elif isinstance(v, dict):
                items.update(_flatten(v, new_key, sep))
            elif isinstance(v, list):
                if v and isinstance(v[0], dict):
                    for i, item in enumerate(v):
                        if isinstance(item, dict):
                            items.update(_flatten(item, f"{new_key}_{i}", sep))
                        else:
                            items[f"{new_key}_{i}"] = str(item) if item is not None else "N/A"
                else:
                    items[new_key] = "; ".join(str(x) for x in v if x is not None) if v else "N/A"
            else:
                items[new_key] = v
        return items

    flat = _flatten(parsed_result)
    return {k: str(v) if v is not None else "N/A" for k, v in flat.items()}


# ===================== URL PROCESSING =====================

def process_single_url(url, prompt):
    """Analyze one URL and return a result dict."""
    try:
        if not url.startswith(("http://", "https://")):
            return {"url": url, "success": False, "error": "Invalid URL format",
                    "data": {"Media URL": url, "Error": "Invalid URL format"}}

        mime_type = detect_media_type(url)
        media_category = get_media_category(mime_type)
        raw_result = analyze_media(url, prompt, mime_type)

        if raw_result and not raw_result.startswith("Error"):
            parsed = extract_json_from_response(raw_result)
            if parsed:
                result_data = {
                    "Media URL": url,
                    "Media Type": media_category,
                    "Raw AI Response": raw_result,
                }
                # Merge all dynamic fields from the AI response
                for key, value in flatten_json_response(parsed).items():
                    readable_key = key.replace("_", " ").title()
                    if readable_key not in result_data:
                        result_data[readable_key] = value
                return {"url": url, "success": True, "data": result_data}
            else:
                return {
                    "url": url, "success": False, "error": "JSON parsing failed",
                    "data": {"Media URL": url, "Media Type": media_category,
                             "Raw AI Response": raw_result, "Error": "JSON parsing failed"},
                }
        else:
            return {
                "url": url, "success": False, "error": raw_result,
                "data": {"Media URL": url, "Media Type": media_category,
                         "Raw AI Response": raw_result, "Error": raw_result},
            }

    except Exception as e:
        return {"url": url, "success": False, "error": str(e),
                "data": {"Media URL": url, "Error": str(e)}}


def process_multiple_urls(urls_list, prompt):
    """Process a list of URLs in parallel batches with progress tracking."""
    results = []
    total = len(urls_list)

    is_bulk = total >= BULK_THRESHOLD
    max_workers = BULK_MAX_CONCURRENT if is_bulk else MAX_CONCURRENT_REQUESTS
    batch_size = BULK_BATCH_SIZE if is_bulk else BATCH_SIZE
    rate_delay = BULK_RATE_DELAY if is_bulk else RATE_LIMIT_DELAY

    if is_bulk:
        st.info(f"Bulk mode activated for {total} URLs.")

    if "progress" not in st.session_state:
        st.session_state.progress = {"completed": 0, "total": total}

    progress_bar = st.progress(0)
    status_text = st.empty()
    time_status = st.empty()
    start_time = time.time()

    for batch_start in range(0, total, batch_size):
        batch_end = min(batch_start + batch_size, total)
        batch_urls = urls_list[batch_start:batch_end]

        try:
            completed = st.session_state.progress["completed"]
            if completed > 0:
                elapsed = time.time() - start_time
                remaining = (total - completed) * (elapsed / completed)
                time_status.text(f"Estimated time remaining: {remaining / 60:.1f} min")
            status_text.text(f"Processing batch {batch_start // batch_size + 1}: URLs {batch_start + 1}–{batch_end}")
        except Exception:
            pass

        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            future_to_info = {
                executor.submit(process_single_url, url, prompt): {"url": url, "index": batch_start + i}
                for i, url in enumerate(batch_urls)
            }
            batch_results = {}
            for future in as_completed(future_to_info):
                info = future_to_info[future]
                idx = info["index"]
                try:
                    result = future.result()
                    result_data = result["data"].copy()
                    result_data["URL Order"] = idx + 1
                    batch_results[idx] = result_data
                    try:
                        st.session_state.progress["completed"] += 1
                        progress_bar.progress(min(st.session_state.progress["completed"] / total, 1.0))
                    except Exception:
                        pass
                except Exception as e:
                    batch_results[idx] = {"Media URL": info["url"], "Error": str(e)}

            for i in range(batch_start, batch_end):
                if i in batch_results:
                    results.append(batch_results[i])

        time.sleep(rate_delay)

    try:
        status_text.text("Processing complete!")
    except Exception:
        pass

    return results


# ===================== CSV PROCESSING =====================

def extract_urls_from_cell(cell_content):
    """Extract all http/https URLs from a single CSV cell."""
    if pd.isna(cell_content) or str(cell_content).strip() in ("", "nan"):
        return []
    cell_str = str(cell_content).strip()
    found = re.findall(r"https?://[^\s,;]+", cell_str)
    urls = [u.rstrip(".,;") for u in found if u.startswith(("http://", "https://"))]
    if not urls and cell_str.startswith(("http://", "https://")):
        urls.append(cell_str)
    return urls


def process_csv_file(uploaded_file, prompt, url_column_name):
    """
    Process a CSV file where one column contains media URLs.
    Returns (enhanced_df, processed_count, url_column) or None on failure.
    """
    try:
        if hasattr(uploaded_file, "seek"):
            uploaded_file.seek(0)

        # Check file is not empty
        if hasattr(uploaded_file, "read"):
            uploaded_file.seek(0, 2)
            size = uploaded_file.tell()
            uploaded_file.seek(0)
            if size == 0:
                st.error("The CSV file is empty.")
                return None

        df = pd.read_csv(uploaded_file, header=0)
        st.info(f"Loaded CSV: {len(df)} rows, {len(df.columns)} columns")

        if url_column_name not in df.columns:
            st.error(f"Column '{url_column_name}' not found. Available: {', '.join(df.columns)}")
            return None

        # Parse each row for URLs
        row_data_list = []
        all_urls = []
        url_to_row_map = {}

        for idx, row in df.iterrows():
            cell = row[url_column_name]
            urls = extract_urls_from_cell(cell)
            row_data_list.append((idx, urls, str(cell).strip() if not pd.isna(cell) else None))
            for url in urls:
                all_urls.append(url)
                if url not in url_to_row_map:
                    url_to_row_map[url] = idx

        st.info(f"Found {len(all_urls)} URLs across {len(row_data_list)} rows.")

        # Preview
        with st.expander("Preview URLs to be processed"):
            for i, (row_idx, urls, _) in enumerate(row_data_list[:10]):
                if urls:
                    st.write(f"Row {row_idx + 1}: {', '.join(urls[:2])}{'...' if len(urls) > 2 else ''}")
                else:
                    st.write(f"Row {row_idx + 1}: No valid URLs")
            if len(row_data_list) > 10:
                st.write(f"... and {len(row_data_list) - 10} more rows")

        # Analyze
        analysis_results = []
        if all_urls:
            st.info("Starting Gemini analysis...")
            analysis_results = process_multiple_urls(all_urls, prompt)
        else:
            st.warning("No valid URLs found. All rows will show N/A.")

        # Collect all dynamic columns from results
        all_columns = set()
        for r in analysis_results:
            if isinstance(r, dict):
                all_columns.update(r.keys())

        preferred_order = ["Media URL", "Media Type", "Raw AI Response", "Error"]
        analysis_columns = [c for c in preferred_order if c in all_columns]
        analysis_columns += sorted(c for c in all_columns if c not in preferred_order)

        url_results_map = {all_urls[i]: r for i, r in enumerate(analysis_results) if i < len(all_urls)}

        def merge_results(results_list):
            """Merge multiple URL results into one row."""
            if not results_list:
                return {col: "N/A" for col in analysis_columns}
            merged = {}
            cols = set().union(*[r.keys() for r in results_list if isinstance(r, dict)])
            for col in cols:
                values = [
                    str(r[col]).strip()
                    for r in results_list
                    if isinstance(r, dict) and r.get(col) not in (None, "N/A", "")
                ]
                if col == "Raw AI Response":
                    merged[col] = " | ".join(values) if values else "N/A"
                else:
                    merged[col] = "; ".join(dict.fromkeys(values)) if values else "N/A"
            for col in analysis_columns:
                merged.setdefault(col, "N/A")
            return merged

        results_data = []
        for csv_row_idx, (original_row_idx, urls_in_row, original_content) in enumerate(row_data_list):
            row_data = {
                "CSV_Row_Number": original_row_idx + 1,
                "Row_Order": csv_row_idx + 1,
                "Original_Cell": original_content or "",
            }
            if urls_in_row:
                row_results = [url_results_map.get(url, {col: "N/A" for col in analysis_columns}) for url in urls_in_row]
                row_data["URL"] = "; ".join(urls_in_row)
                row_data["URL_Count"] = len(urls_in_row)
                merged = merge_results(row_results)
                row_data.update(merged)
            elif original_content:
                row_data.update({"URL": original_content, "URL_Count": 0, "Error": "Invalid URL format"})
                row_data.update({col: "N/A" for col in analysis_columns})
            else:
                row_data.update({"URL": "", "URL_Count": 0, "Error": "Empty row"})
                row_data.update({col: "N/A" for col in analysis_columns})
            results_data.append(row_data)

        enhanced_df = pd.DataFrame(results_data)
        return enhanced_df, len(analysis_results), url_column_name

    except Exception as e:
        st.error(f"Error processing CSV file: {e}")
        return None


# ===================== MAIN UI =====================

st.header("Analyze Media with Gemini AI")
st.info(f"Model: **{MODEL_ID}** | Location: **{LOCATION}**")

with st.form("media_analysis_form"):
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Input")

        media_url = st.text_input(
            "Single Media URL:",
            placeholder="https://example.com/image.jpg or https://example.com/video.mp4",
        )

        st.markdown("**OR**")

        multiple_urls = st.text_area(
            "Multiple URLs (one per line):",
            placeholder="https://example.com/image1.jpg\nhttps://example.com/video1.mp4",
            height=150,
        )

        st.markdown("**OR**")

        uploaded_file = st.file_uploader(
            "Upload CSV file with URLs:",
            type=["csv"],
            help="CSV with one column containing media URLs (header on row 1).",
        )

        url_column_name = None
        if uploaded_file is not None:
            try:
                uploaded_file.seek(0)
                file_content = uploaded_file.read()
                st.session_state.csv_file_content = (
                    file_content if isinstance(file_content, bytes) else file_content.encode("utf-8")
                )
                st.session_state.csv_file_name = uploaded_file.name
            except Exception as e:
                st.error(f"Error reading uploaded file: {e}")
                st.session_state.csv_file_content = None

            try:
                if st.session_state.csv_file_content:
                    temp = io.BytesIO(st.session_state.csv_file_content)
                    temp_df = pd.read_csv(temp, header=0, nrows=0)
                    cols = temp_df.columns.tolist()
                    url_column_name = cols[0]
                    st.session_state.csv_url_column = url_column_name
                    if len(cols) == 1:
                        st.success(f"Single column detected: `{url_column_name}`")
                    else:
                        st.warning(f"Multiple columns found — using first: `{url_column_name}`")
            except Exception as e:
                st.error(f"Could not read CSV columns: {e}")
        elif st.session_state.csv_url_column:
            url_column_name = st.session_state.csv_url_column
            st.info(f"Using stored column: `{url_column_name}`")

        # Prompt selection
        prompt_options = list(PROMPT_FILES.keys())
        selected_key = st.selectbox(
            "Select Prompt Variant:",
            options=prompt_options,
            help="Choose a prompt variant. Add more by placing .txt files in /prompts and updating PROMPT_FILES.",
        )
        selected_prompt = get_prompt(selected_key)

        prompt = st.text_area(
            "Analysis Prompt:",
            value=selected_prompt,
            height=200,
            help=f"Loaded from: prompts/{PROMPT_FILES.get(selected_key, 'default_prompt.txt')}",
        )

        col1a, col1b, col1c = st.columns(3)
        with col1a:
            submit_single = st.form_submit_button("Analyze Single URL")
        with col1b:
            submit_multiple = st.form_submit_button("Analyze Multiple URLs")
        with col1c:
            submit_csv = st.form_submit_button("Process CSV File")

    with col2:
        st.subheader("How to Use")
        st.markdown("""
        **What this tool does**

        Sends media URLs to Google Gemini and returns structured JSON analysis.
        The output columns adapt dynamically to whatever your prompt asks for.

        ---

        **Three input modes**

        - **Single URL** — paste one image or video URL for immediate analysis
        - **Multiple URLs** — paste several URLs (one per line) for batch processing
        - **CSV Upload** — upload a CSV with a column of URLs for bulk analysis

        ---

        **CSV format**
        ```
        url
        https://example.com/video1.mp4
        https://example.com/image1.jpg
        ```

        ---

        **Supported media types**
        - Images: JPG, PNG, GIF, BMP, WebP
        - Videos: MP4, AVI, MOV, WMV, FLV, WebM, MKV

        ---

        **Customizing prompts**

        Place `.txt` files in the `/prompts` directory and register them in
        `PROMPT_FILES` at the top of the script. The app will load them automatically.

        ---

        **Performance**
        - Standard mode: up to 5 parallel requests (< 20 URLs)
        - Bulk mode: up to 12 parallel requests (≥ 20 URLs)
        - Automatic retries with exponential backoff
        """)


# ===================== SINGLE URL ANALYSIS =====================

if submit_single and media_url and prompt:
    if not media_url.startswith(("http://", "https://")):
        st.error("Please enter a valid URL starting with http:// or https://")
    else:
        with st.spinner("Analyzing media..."):
            mime = detect_media_type(media_url)
            st.info(f"Detected media type: {mime} ({get_media_category(mime)})")
            result = analyze_media(media_url, prompt, mime)

            if result and not result.startswith("Error"):
                parsed = extract_json_from_response(result)
                if parsed:
                    st.success("Analysis complete!")
                    st.subheader("Result")
                    st.json(parsed)
                else:
                    st.warning("Response could not be parsed as JSON.")
                    st.subheader("Raw Response")
                    st.write(result)
            else:
                st.error(f"Analysis failed: {result}")


# ===================== MULTIPLE URL ANALYSIS =====================

if submit_multiple and multiple_urls and prompt:
    urls_list = [u.strip() for u in multiple_urls.split("\n") if u.strip()]
    if not urls_list:
        st.error("Please enter at least one URL.")
    else:
        st.info(f"Processing {len(urls_list)} URLs...")
        batch_results = process_multiple_urls(urls_list, prompt)
        st.success(f"Processed {len(batch_results)} URLs.")

        if batch_results:
            st.subheader("Results")
            df = pd.DataFrame(batch_results)
            st.dataframe(df, use_container_width=True)

            buf = io.StringIO()
            df.to_csv(buf, index=False, sep=";")
            st.download_button(
                label="Download Results as CSV",
                data=buf.getvalue(),
                file_name="results.csv",
                mime="text/csv",
            )


# ===================== CSV FILE ANALYSIS =====================

csv_file_to_process = uploaded_file if uploaded_file is not None else None
if csv_file_to_process is None and st.session_state.csv_file_content is not None:
    try:
        content = st.session_state.csv_file_content
        if content:
            csv_file_to_process = io.BytesIO(content if isinstance(content, bytes) else content.encode("utf-8"))
            csv_file_to_process.name = st.session_state.csv_file_name or "uploaded_file.csv"
    except Exception as e:
        st.error(f"Error restoring uploaded file: {e}")

csv_url_column = url_column_name or st.session_state.csv_url_column

if submit_csv and csv_file_to_process and prompt and csv_url_column:
    with st.spinner("Processing CSV file..."):
        try:
            if hasattr(csv_file_to_process, "seek"):
                csv_file_to_process.seek(0)
            csv_result = process_csv_file(csv_file_to_process, prompt, csv_url_column)
        except Exception as e:
            st.error(f"Error preparing file: {e}")
            csv_result = None

        if csv_result:
            enhanced_df, processed_count, url_col = csv_result
            st.success(f"Processed {processed_count} URLs from CSV.")
            st.subheader("Results")
            st.dataframe(enhanced_df, use_container_width=True)

            # Download
            if "Row_Order" in enhanced_df.columns:
                enhanced_df = enhanced_df.sort_values("Row_Order")

            buf = io.StringIO()
            enhanced_df.to_csv(buf, index=False, sep=";")
            file_label = getattr(csv_file_to_process, "name", "results.csv")
            st.download_button(
                label="Download Complete Results as CSV",
                data=buf.getvalue(),
                file_name=f"analysis_{file_label}",
                mime="text/csv",
                use_container_width=True,
            )

elif submit_csv:
    parts = []
    if not csv_file_to_process:
        parts.append("No CSV file uploaded.")
    if not csv_url_column:
        parts.append("Could not determine URL column.")
    if not prompt:
        parts.append("Prompt is empty.")
    st.error("Cannot process: " + " ".join(parts))


# ===================== FOOTER =====================

st.markdown("---")
st.markdown("*Powered by Google Gemini via Vertex AI*")
