# elec-lab-5 - Week 12: Reflection on Chart Generation

Agentic workflow that generates a matplotlib chart with an LLM, executes it, has a
multi-modal LLM critique the rendered image + code, and regenerates an improved chart.

## Pipeline

1. **V1** - LLM writes plotting code for the instruction (tagged `<execute_python>`)
2. **Execute** - code runs against `df`; on error the model gets the traceback and one repair attempt
3. **Reflect** - vision LLM sees `chart_v1.png` + the code and returns `{"feedback": ...}` plus refined code
4. **V2** - refined code runs and produces `chart_v2.png`

## Files

| File | Purpose |
|------|---------|
| `reflection_lab.py` | The workflow (V1 -> reflect -> V2), CLI-configurable models and prompt presets |
| `utils.py` | Helpers: LLM gateway client, data loading, image encoding, safe code execution |
| `WhatYouNeedtoRunSomeHow.py` | Original lab scaffold (kept for reference) |
| `coffee_sales.csv` | Dataset (3,636 coffee transactions) |
| `runs/` | Experiment artifacts: both chart versions, code, feedback (`result.json`) |

## Setup

```bash
python3 -m venv .venv && .venv/bin/pip install openai pandas matplotlib python-dotenv pillow ipython
```

Create `.env` (not committed):

```
OPENCODE_API_KEY=<your key>
OPENCODE_BASE_URL=https://opencode.ai/inference/openai/v1
```

All models are served through the OpenCode gateway with OpenAI-compatible IDs
(`opencode-go/<model>`). The reflector must be vision-capable.

## Usage

```bash
.venv/bin/python reflection_lab.py --gen-model minimax-m3.1-flash --reflect-model qwen3.8-flash
.venv/bin/python reflection_lab.py --gen-model glm-5.4 --reflect-model claude-haiku-5-5 --prompt-preset rubric
```

Prompt presets (`--prompt-preset`): `default`, `rubric` (four critique axes), `minimal` (styling only).

## Results

Every run produced both charts. The reflection changed concrete things in V2:
empty-data guards, bar ordering by the recent year, legend moved outside the plot,
larger fonts, tighter label spacing, lighter spines. The `rubric` preset pushed the
critique toward data-accuracy checks; `minimal` kept it to styling. See `runs/*/result.json`.
