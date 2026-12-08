"""
Week 12 lab: reflection pattern for chart generation.

Pipeline:
  1) V1  - LLM writes matplotlib code for the instruction
  2) run - execute V1 code -> chart_v1.png
  3) reflect - vision LLM critiques the chart image + code -> feedback + improved code
  4) V2  - execute improved code -> chart_v2.png

Everything goes through the OpenCode gateway (see utils.py / .env).

Usage:
  python reflection_lab.py --gen-model minimax-m3.1-flash --reflect-model qwen3.8-flash
  python reflection_lab.py --gen-model glm-5.4 --reflect-model claude-haiku-5-5 --run-name glm_h5
"""

import argparse
import json
import os
import re

import utils

GO_PREFIX = "opencode-go/"


def go(model: str) -> str:
    """Normalize a model name to the OpenCode Go provider id."""
    return model if model.startswith(GO_PREFIX) else GO_PREFIX + model


# ---------------------------------------------------------------------------
# V1: generate chart code
# ---------------------------------------------------------------------------
def generate_chart_code(instruction: str, model: str, out_path_v1: str) -> str:
    prompt = f"""
    You are a data visualization expert.

    Return your answer *strictly* in this format:

    <execute_python>
    # valid python code here
    </execute_python>

    Do not add explanations, only the tags and the code.

    The code should create a visualization from a DataFrame 'df' with these columns:
    - date   (datetime64 - already parsed; use df['date'].dt.year, df['date'].dt.month, etc.)
    - time   (string, HH:MM - do NOT concatenate or combine with the date column)
    - cash_type (string: 'card' or 'cash')
    - card (string)
    - price (number)
    - coffee_name (string)
    - quarter (int, 1-4 - already computed, use directly)
    - month  (int, 1-12 - already computed, use directly)
    - year   (int, e.g. 2024 - already computed, use directly)

    User instruction: {instruction}

    Requirements for the code:
    1. Assume the DataFrame is already loaded as 'df'.
    2. Use matplotlib for plotting.
    3. Add clear title, axis labels, and legend if needed.
    4. Save the figure as '{out_path_v1}' with dpi=300.
    5. Do not call plt.show().
    6. Close all plots with plt.close().
    7. Add all necessary import python statements
    8. CRITICAL: 'date' is datetime64 - never use string concatenation on it.
       Filter by year/quarter using the 'year' and 'quarter' integer columns.
    9. Do NOT use ax.bar_label / plt.bar_label. If you want value labels, use ax.text with f-strings.
    10. Only use plain format strings such as f"{{v:,.0f}}" (no spaces inside the format specifier).
    11. Stick to basic, widely supported matplotlib functions (bar, plot, legend, title, xlabel, ylabel, tight_layout, savefig).

    Return ONLY the code wrapped in <execute_python> tags.
    """
    return utils.get_response(go(model), prompt)


# ---------------------------------------------------------------------------
# Reflection: critique chart image + code, then regenerate
# ---------------------------------------------------------------------------
def reflect_on_image_and_regenerate(
    chart_path: str,
    instruction: str,
    model_name: str,
    out_path_v2: str,
    code_v1: str,
    extra_instructions: str = "",
) -> tuple[str, str]:
    """Critique the chart IMAGE and the original code against the instruction,
    then return refined matplotlib code. Returns (feedback, refined_code_with_tags)."""
    media_type, b64 = utils.encode_image_b64(chart_path)

    prompt = f"""
    You are a data visualization expert.
    Your task: critique the attached chart and the original code against the given instruction,
    then return improved matplotlib code.

    Original code (for context):
    {code_v1}

    OUTPUT FORMAT (STRICT):
    1) First line: a valid JSON object with ONLY the "feedback" field.
    Example: {{"feedback": "The legend is unclear and the axis labels overlap."}}

    2) After a newline, output ONLY the refined Python code wrapped in:
    <execute_python>
    ...
    </execute_python>

    3) Import all necessary libraries in the code. Don't assume any imports from the original code.

    HARD CONSTRAINTS:
    - Do NOT include Markdown, backticks, or any extra prose outside the two parts above.
    - Use pandas/matplotlib only (no seaborn).
    - Assume df already exists; do not read from files.
    - Save to '{out_path_v2}' with dpi=300.
    - Always call plt.close() at the end (no plt.show()).
    - Include all necessary import statements.
    - Do NOT use ax.bar_label / plt.bar_label. If you want value labels, use ax.text with f-strings.
    - Only use plain format strings such as f"{{v:,.0f}}" (no spaces inside the format specifier).
    - Stick to basic, widely supported matplotlib functions.

    IMPORTANT: The 'date' column is already a pandas datetime64 type.
    - Do NOT concatenate 'date' with 'time' using string operations.
    - To filter by year/quarter, use: df[df['year'] == 2024] or df['date'].dt.year == 2024
    - The 'quarter' and 'year' columns already exist as integers; use them directly.

    Schema (columns available in df):
    - date   (datetime64 - already parsed; use df['date'].dt.year, etc.)
    - time   (string, HH:MM - do NOT concatenate with date)
    - cash_type (string: 'card' or 'cash')
    - card   (string)
    - price  (float)
    - coffee_name (string)
    - quarter (int, 1-4)
    - month  (int, 1-12)
    - year   (int)

    CRITICAL TYPE RULE: 'date' is already datetime64.
    - NEVER do: df['date'] + ' ' + df['time']  <- this will crash
    - ALWAYS filter by year/quarter using the integer columns: df[df['year'] == 2024]

    Instruction:
    {instruction}

    Extra guidance for this reflection round:
    {extra_instructions or "(none)"}
    """

    model = go(model_name)
    lower = model_name.lower()
    if "claude" in lower or "anthropic" in lower:
        content = utils.image_anthropic_call(model, prompt, media_type, b64)
    else:
        content = utils.image_openai_call(model, prompt, media_type, b64)

    # --- Parse ONLY the first JSON line (feedback) ---
    lines = content.strip().splitlines()
    json_line = lines[0].strip() if lines else ""

    try:
        obj = json.loads(json_line)
    except Exception as e:
        m_json = re.search(r"\{.*?\}", content, flags=re.DOTALL)
        if m_json:
            try:
                obj = json.loads(m_json.group(0))
            except Exception as e2:
                obj = {"feedback": f"Failed to parse JSON: {e2}"}
        else:
            obj = {"feedback": f"Failed to find JSON: {e}"}

    # --- Extract refined code from <execute_python>...</execute_python> ---
    m_code = re.search(r"<execute_python>([\s\S]*?)</execute_python>", content)
    refined_code_body = m_code.group(1).strip() if m_code else ""
    refined_code = utils.ensure_execute_python_tags(refined_code_body)

    feedback = str(obj.get("feedback", "")).strip()
    return feedback, refined_code


PROMPT_PRESETS = {
    "default": "",
    "rubric": (
        "Critique on exactly these four axes and name each one in the feedback: "
        "(1) chart type appropriateness for the data, (2) data accuracy and aggregation, "
        "(3) readability (labels, legend, ordering), (4) aesthetics (color, spacing). "
        "Then fix at most the three highest-impact issues in the code."
    ),
    "minimal": (
        "Keep the same chart type and the same data aggregation. "
        "Only fix labels, colors, legend placement and layout spacing."
    ),
}


# ---------------------------------------------------------------------------
# End-to-end workflow
# ---------------------------------------------------------------------------
def run_workflow(
    dataset_path: str,
    user_instructions: str,
    generation_model: str,
    reflection_model: str,
    image_basename: str = "chart",
    prompt_preset: str = "default",
):
    df = utils.load_and_prepare_data(dataset_path)
    utils.print_html(df.sample(n=5), title="Random Sample of Dataset")

    out_v1 = f"{image_basename}_v1.png"
    out_v2 = f"{image_basename}_v2.png"
    os.makedirs(os.path.dirname(out_v1) or ".", exist_ok=True)

    utils.print_html("Step 1: Generating chart code (V1)")
    code_v1 = generate_chart_code(instruction=user_instructions, model=generation_model, out_path_v1=out_v1)
    utils.print_html(code_v1, title="LLM output with first draft code (V1)")

    utils.print_html("Step 2: Executing chart code (V1)")
    match = re.search(r"<execute_python>([\s\S]*?)</execute_python>", code_v1)
    if match:
        utils.run_generated_code(match.group(1).strip(), df, model=go(generation_model))
    utils.print_html(out_v1, is_image=True, title="Generated Chart (V1)")

    if not os.path.exists(out_v1):
        return {"error": "V1 code did not produce a chart", "code_v1": code_v1}

    utils.print_html("Step 3: Reflecting on V1 (image + code) and generating improvements")
    feedback, code_v2 = reflect_on_image_and_regenerate(
        chart_path=out_v1,
        instruction=user_instructions,
        model_name=reflection_model,
        out_path_v2=out_v2,
        code_v1=code_v1,
        extra_instructions=PROMPT_PRESETS.get(prompt_preset, ""),
    )
    utils.print_html(feedback, title="Reflection feedback on V1")
    utils.print_html(code_v2, title="LLM output with revised code (V2)")

    utils.print_html("Step 4: Executing refined chart code (V2)")
    match = re.search(r"<execute_python>([\s\S]*?)</execute_python>", code_v2)
    if match:
        utils.run_generated_code(match.group(1).strip(), df, model=go(reflection_model))
    utils.print_html(out_v2, is_image=True, title="Regenerated Chart (V2)")

    return {
        "generation_model": generation_model,
        "reflection_model": reflection_model,
        "code_v1": code_v1,
        "chart_v1": out_v1,
        "feedback": feedback,
        "code_v2": code_v2,
        "chart_v2": out_v2 if os.path.exists(out_v2) else None,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--gen-model", default="minimax-m3.1-flash")
    p.add_argument("--reflect-model", default="qwen3.8-flash")
    p.add_argument("--instruction", default="Create a plot comparing Q1 coffee sales in 2024 and 2025 using the data in coffee_sales.csv.")
    p.add_argument("--run-name", default=None)
    p.add_argument("--prompt-preset", choices=list(PROMPT_PRESETS), default="default")
    args = p.parse_args()

    run_name = args.run_name or f"gen-{args.gen_model}_ref-{args.reflect_model}".replace("/", "_")
    if args.prompt_preset != "default":
        run_name += f"_prompt-{args.prompt_preset}"
    outdir = os.path.join("runs", run_name)

    result = run_workflow(
        dataset_path="coffee_sales.csv",
        user_instructions=args.instruction,
        generation_model=args.gen_model,
        reflection_model=args.reflect_model,
        image_basename=os.path.join(outdir, "chart"),
        prompt_preset=args.prompt_preset,
    )

    os.makedirs(outdir, exist_ok=True)
    with open(os.path.join(outdir, "result.json"), "w") as f:
        json.dump(result, f, indent=2)
    print(f"\nArtifacts saved under {outdir}/")
