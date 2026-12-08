# === Standard Library ===
import os
import re
import json
import base64
import mimetypes
from pathlib import Path

# === Third-Party ===
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image  # (kept if you need it elsewhere)
from dotenv import load_dotenv
from openai import OpenAI
from html import escape

# === Env & Clients ===
load_dotenv()
opencode_api_key = os.getenv("OPENCODE_API_KEY")
opencode_base_url = os.getenv("OPENCODE_BASE_URL", "https://opencode.ai/inference/openai/v1")
opencode_session = os.getenv("OPENCODE_SESSION", "lab-week12")

# All models (OpenAI, Anthropic, Google, ...) are reached through the
# OpenCode gateway, which speaks the OpenAI-compatible API.
openai_client = OpenAI(
    api_key=opencode_api_key,
    base_url=opencode_base_url,
    default_headers={"x-opencode-session": opencode_session},
)


def get_response(model: str, prompt: str) -> str:
    response = openai_client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
    )
    return response.choices[0].message.content or ""
    
# === Data Loading ===
def load_and_prepare_data(csv_path: str) -> pd.DataFrame:
    """Load CSV and derive date parts commonly used in charts."""
    df = pd.read_csv(csv_path)
    # Be tolerant if 'date' exists
    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"], errors="coerce")
        df["quarter"] = df["date"].dt.quarter
        df["month"] = df["date"].dt.month
        df["year"] = df["date"].dt.year
    return df

# === Helpers ===
def make_schema_text(df: pd.DataFrame) -> str:
    """Return a human-readable schema from a DataFrame."""
    return "\n".join(f"- {c}: {dt}" for c, dt in df.dtypes.items())

def ensure_execute_python_tags(text: str) -> str:
    """Normalize code to be wrapped in <execute_python>...</execute_python>."""
    text = text.strip()
    # Strip ```python fences if present
    text = re.sub(r"^```(?:python)?\s*|\s*```$", "", text).strip()
    if "<execute_python>" not in text:
        text = f"<execute_python>\n{text}\n</execute_python>"
    return text

def encode_image_b64(path: str) -> tuple[str, str]:
    """Return (media_type, base64_str) for an image file path."""
    mime, _ = mimetypes.guess_type(path)
    media_type = mime or "image/png"
    with open(path, "rb") as f:
        b64 = base64.b64encode(f.read()).decode("utf-8")
    return media_type, b64


import base64
from IPython.display import HTML, display
import pandas as pd
from typing import Any

def _notebook_env() -> bool:
    """True when running inside a Jupyter kernel (so HTML display makes sense)."""
    try:
        from IPython import get_ipython
        ip = get_ipython()
        return ip is not None and "IPKernelApp" in getattr(ip, "config", {})
    except Exception:
        return False


def print_html(content: Any, title: str | None = None, is_image: bool = False):
    """
    Pretty-print inside a styled card.
    - If is_image=True and content is a string: treat as image path/URL and render <img>.
    - If content is a pandas DataFrame/Series: render as an HTML table.
    - Otherwise (strings/others): show as code/text in <pre><code>.
    Outside Jupyter the card is skipped and plain text is printed instead.
    """
    if not _notebook_env():
        if title:
            print(f"== {title} ==")
        if is_image and isinstance(content, str):
            print(f"[image] {content}")
        elif isinstance(content, (pd.DataFrame, pd.Series)):
            print(content.to_string())
        else:
            print(content)
        return

    try:
        from html import escape as _escape
    except ImportError:
        _escape = lambda x: x

    def image_to_base64(image_path: str) -> str:
        with open(image_path, "rb") as img_file:
            return base64.b64encode(img_file.read()).decode("utf-8")

    # Render content
    if is_image and isinstance(content, str):
        b64 = image_to_base64(content)
        rendered = f'<img src="data:image/png;base64,{b64}" alt="Image" style="max-width:100%; height:auto; border-radius:8px;">'
    elif isinstance(content, pd.DataFrame):
        rendered = content.to_html(classes="pretty-table", index=False, border=0, escape=False)
    elif isinstance(content, pd.Series):
        rendered = content.to_frame().to_html(classes="pretty-table", border=0, escape=False)
    elif isinstance(content, str):
        rendered = f"<pre><code>{_escape(content)}</code></pre>"
    else:
        rendered = f"<pre><code>{_escape(str(content))}</code></pre>"

    css = """
    <style>
    .pretty-card{
      font-family: ui-sans-serif, system-ui;
      border: 2px solid transparent;
      border-radius: 14px;
      padding: 14px 16px;
      margin: 10px 0;
      background: linear-gradient(#fff, #fff) padding-box,
                  linear-gradient(135deg, #3b82f6, #9333ea) border-box;
      color: #111;
      box-shadow: 0 4px 12px rgba(0,0,0,.08);
    }
    .pretty-title{
      font-weight:700;
      margin-bottom:8px;
      font-size:14px;
      color:#111;
    }
    /* 🔒 Only affects INSIDE the card */
    .pretty-card pre, 
    .pretty-card code {
      background: #f3f4f6;
      color: #111;
      padding: 8px;
      border-radius: 8px;
      display: block;
      overflow-x: auto;
      font-size: 13px;
      white-space: pre-wrap;
    }
    .pretty-card img { max-width: 100%; height: auto; border-radius: 8px; }
    .pretty-card table.pretty-table {
      border-collapse: collapse;
      width: 100%;
      font-size: 13px;
      color: #111;
    }
    .pretty-card table.pretty-table th, 
    .pretty-card table.pretty-table td {
      border: 1px solid #e5e7eb;
      padding: 6px 8px;
      text-align: left;
    }
    .pretty-card table.pretty-table th { background: #f9fafb; font-weight: 600; }
    </style>
    """

    title_html = f'<div class="pretty-title">{title}</div>' if title else ""
    card = f'<div class="pretty-card">{title_html}{rendered}</div>'
    display(HTML(css + card))

    

    
def _image_call(model_name: str, prompt: str, media_type: str, b64: str) -> str:
    """Send text + image through the OpenCode gateway (OpenAI-compatible)."""
    data_url = f"data:{media_type};base64,{b64}"
    resp = openai_client.chat.completions.create(
        model=model_name,
        messages=[{
            "role": "user",
            "content": [
                {"type": "text", "text": prompt},
                {"type": "image_url", "image_url": {"url": data_url}},
            ],
        }],
    )
    return (resp.choices[0].message.content or "").strip()


def image_anthropic_call(model_name: str, prompt: str, media_type: str, b64: str) -> str:
    """Kept for the lab's routing logic: Claude models also go through the gateway."""
    return _image_call(model_name, prompt, media_type, b64)


def image_openai_call(model_name: str, prompt: str, media_type: str, b64: str) -> str:
    return _image_call(model_name, prompt, media_type, b64)

# === Safe execution of LLM-generated code ===
import traceback as _traceback


def extract_code(text: str) -> str:
    """Return the code inside <execute_python>...</execute_python> (or the raw text if no tags)."""
    m = re.search(r"<execute_python>([\s\S]*?)</execute_python>", text)
    code = m.group(1) if m else text
    code = re.sub(r"^```(?:python)?\s*|\s*```$", "", code.strip()).strip()
    return code


def run_generated_code(code: str, df: pd.DataFrame, model: str = "gpt-4o-mini", max_retries: int = 1) -> str:
    """
    Execute LLM-generated plotting code with a fresh namespace containing `df`.
    If it raises, send the code + traceback back to the model, ask for a corrected
    version and retry (at most `max_retries` times). Returns the code that finally ran.
    Never raises: on repeated failure it prints the error and returns the last code.
    """
    code = extract_code(code)
    for attempt in range(max_retries + 1):
        try:
            exec(code, {"df": df})
            return code
        except Exception:
            tb = _traceback.format_exc()
            if attempt == max_retries:
                print_html(tb, title="❌ Generated code failed after retries")
                return code
            print_html(tb, title=f"⚠️ Generated code failed (attempt {attempt + 1}); asking the model to fix it")
            fix_prompt = f"""
The following Python/matplotlib code raised an error when executed.
Fix the code so it runs without errors and produces the same chart.

Rules:
- Keep the same intent, title, labels and output path.
- Do NOT use ax.bar_label / plt.bar_label; if value labels are needed use ax.text with f-strings.
- Only use plain format strings like f"{{v:,.0f}}" (no spaces inside format specifiers).
- Use pandas/matplotlib only. Assume df already exists. Do not call plt.show(); call plt.close() at the end.
- Return ONLY the corrected code wrapped in <execute_python></execute_python> tags, no prose.

Error:
{tb}

Code:
{code}
"""
            code = extract_code(get_response(model, fix_prompt))
