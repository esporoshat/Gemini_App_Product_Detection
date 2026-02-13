# Media Analyzer — Powered by Google Gemini AI

A Streamlit web app that sends image and video URLs to Google Gemini (via Vertex AI) and returns structured JSON analysis. The output columns adapt dynamically to whatever your prompt asks for, making it easy to repurpose for any visual analysis task.

---

## Features

- **Three input modes** — single URL, pasted list of URLs, or CSV file upload
- **Parallel batch processing** with automatic bulk mode for large sets
- **Dynamic output columns** — no hardcoded schema; columns are built from the AI's JSON response
- **Prompt variants** — swap or extend prompts by dropping `.txt` files into `/prompts`
- **CSV export** — download results as a semicolon-delimited CSV ready for Excel
- **Retry logic** — exponential backoff on server errors and timeouts

---

## Requirements

- Python 3.9+
- A Google Cloud project with the **Vertex AI API** enabled
- A **service account** with the `Vertex AI User` role
- A service account key file (JSON)

---

## Installation

```bash
git clone https://github.com/your-username/media-analyzer.git
cd media-analyzer
pip install -r requirements.txt
```

### `requirements.txt`

```
streamlit
requests
google-auth
pandas
```

---

## Configuration

The app is configured via environment variables. You can also edit the constants directly at the top of `app.py`.

| Variable | Description | Default |
|---|---|---|
| `SERVICE_ACCOUNT_FILE` | Path to your GCP service account JSON key | `service_account.json` |
| `PROJECT_ID` | Your Google Cloud project ID | `your-gcp-project-id` |
| `LOCATION` | Vertex AI region | `us-central1` |
| `MODEL_ID` | Gemini model to use | `gemini-2.0-flash` |

**Option 1 — Environment variables (recommended)**

```bash
export SERVICE_ACCOUNT_FILE="/path/to/key.json"
export PROJECT_ID="my-gcp-project"
export LOCATION="us-central1"
export MODEL_ID="gemini-2.0-flash"
```

**Option 2 — Edit `app.py` directly**

```python
SERVICE_ACCOUNT_FILE = "path/to/key.json"
PROJECT_ID = "my-gcp-project"
```

> ⚠️ Never commit your service account key to version control. Add it to `.gitignore`.

---

## Running the App

```bash
streamlit run app.py
```

The app will open in your browser at `http://localhost:8501`.

---

## Project Structure

```
media-analyzer/
├── app.py                  # Main Streamlit application
├── requirements.txt
├── .gitignore
├── README.md
└── prompts/
    └── default_prompt.txt  # Default analysis prompt (auto-loaded)
```

---

## Customizing Prompts

Prompts live in the `/prompts` directory as plain `.txt` files. The app loads them at startup and makes them selectable from a dropdown.

**To add a new prompt variant:**

1. Create a file in `/prompts`, e.g. `prompts/product_audit.txt`
2. Register it in `PROMPT_FILES` at the top of `app.py`:

```python
PROMPT_FILES = {
    "default": "default_prompt.txt",
    "product_audit": "product_audit.txt",
}
```

3. Restart the app — the new variant will appear in the dropdown.

**Prompt format**

Your prompt should instruct Gemini to return a single JSON object. For example:

```
Analyze the provided media and return a JSON object with the following fields:
{
  "detected_items": [{"name": "...", "category": "..."}],
  "on_screen_text": "...",
  "content_type": "advertisement | tutorial | event | other",
  "topics": ["..."]
}
```

The app will automatically flatten nested JSON and use the keys as column headers in the output CSV.

---

## Input Modes

### Single URL
Paste one image or video URL. Results are displayed as formatted JSON in the browser.

### Multiple URLs
Paste several URLs (one per line). Results are displayed as a table and can be downloaded as CSV.

### CSV Upload
Upload a CSV file where one column contains media URLs. The app:
- Auto-detects the URL column (uses the first column by default)
- Supports multiple URLs per cell (comma or semicolon separated)
- Merges results from multiple URLs in the same row
- Returns one output row per input row, preserving original order

**Expected CSV format:**
```csv
url
https://example.com/video1.mp4
https://example.com/image1.jpg
```

---

## Supported Media Types

| Type | Extensions |
|---|---|
| Image | `.jpg`, `.jpeg`, `.png`, `.gif`, `.bmp`, `.webp` |
| Video | `.mp4`, `.avi`, `.mov`, `.wmv`, `.flv`, `.webm`, `.mkv` |
| Audio | `.mp3`, `.wav`, `.aac`, `.ogg`, `.flac` |

> URLs must be **publicly accessible**. Private S3 buckets, URLs behind authentication, or URLs blocked by `robots.txt` will return a 400 error.

---

## Performance Settings

| Setting | Standard Mode | Bulk Mode (≥ 20 URLs) |
|---|---|---|
| Max concurrent requests | 5 | 12 |
| Batch size | 8 | 25 |
| Rate limit delay | 0.8s | 0.2s |

These can be tuned at the top of `app.py`.

---

## Notes

- The app uses **service account authentication** with the `cloud-platform` OAuth scope.
- Images are downloaded and sent as **base64 inline data** for reliability. Videos are sent as a `file_uri` reference.
- If the model's response cannot be parsed as JSON, the raw text is still saved in the `Raw AI Response` column.
- All processing is done server-side; no media files are stored by the app.
