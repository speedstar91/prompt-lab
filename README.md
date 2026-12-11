# M3 Lab: Prompt Engineering with local Ollama models

**Goal:** take one unreliable prompt to a repeatable instruction, and prove it with evidence across repeated runs.
**Cost: zero.** Everything runs on your laptop through Ollama. No API key, no credit card, no per-token bill.
**One story throughout:** you build the *email triage* step of a support system: given a customer email, return `category`, `priority` and `needs_human` as JSON that code can read.

## Two ways to run this lab
| | Notebooks (`notebooks/`) | Module run (`python -m plab`) |
|---|---|---|
| For | **Understanding**: one idea per step, predict, run, notice | **Doing it all at once**: the whole experiment in one command |
| Use when | learning each concept | you want the full comparison, or notebooks will not run |

## Setup (do this before class, 15 minutes)
1. Install **Ollama** (ollama.com) and the models:
   ```
   ollama pull llama3.2:3b
   ollama pull qwen2.5:7b
   ollama list
   ```
2. Install **Python 3.10+** and **VS Code** with the **Python** and **Jupyter** extensions.
3. Open this folder in VS Code (File > Open Folder).
4. Check everything:
   ```
   python -m plab check
   ```
   You should see `Lab models OK`. If your `ollama list` shows different names, edit `MODELS` in `plab/settings.py`.

There is nothing to `pip install`: the code uses only the Python standard library. (Notebooks need VS Code's Jupyter kernel, which VS Code offers to install the first time.)

## The notebooks (90 minutes in class, in this order)
| # | Notebook | Min | You will understand |
|---|---|---|---|
| 00 | `00_warmup_tokens_latency_cost` | 30 | tokens, latency (load/read/write), time to first token, cost and capacity, measured by you |
| 01 | `01_prompt_anatomy` | 12 | the parts of a prompt and which ones earn their place |
| 02 | `02_few_shot` | 10 | when examples help, and when they bias the model |
| 03 | `03_decoding_and_determinism` | 13 | temperature, seed, truncation, repeatability |
| 04 | `04_prompt_lab` | 25 | v0 to a repeatable prompt, with evidence, holdout and a model check |

**Running a notebook in VS Code:** open the `.ipynb` file, click *Select Kernel* (top right) and choose your Python. Press **Run All** or step through with Shift+Enter. If a cell fails, read the last line of the error: it usually says what to fix.

## The module run (whole experiment in one go)
```
python -m plab prompts                       # list prompt versions
python -m plab show v2_system_rules          # read one
python -m plab run                           # v0..v3 x both models x 12 cases x 3 repeats
python -m plab report --failures 3           # summary table + the 3 most-failed cases
```
Useful options: `--limit 6` (fewer cases), `--repeats 5`, `--prompts v2_system_rules v3_fewshot`, `--models llama3.2:3b`, `--temperature 0`, `--seed 42`, `--split holdout`.
`run` prints an estimate of how long it will take before starting. The 7B model is slower; use `--limit 6` to rehearse.

## Troubleshooting
| Symptom | Fix |
|---|---|
| `Cannot reach Ollama` | Start the Ollama app, then run `ollama list` |
| `Model(s) not installed` | `ollama pull <name>`, or edit `MODELS` in `plab/settings.py` |
| Very slow | Close other apps; use `--limit 6`; the first call is slow because the model is loading |
| Notebook kernel blocked ("DLL load failed", "Application Control") | Use the module run above. It needs no kernel |
| All outputs fail to parse | Open `results/*.jsonl` and read the `output` field |

## Layout
```
notebooks/   step-by-step notebooks 00-04
plab/        the code: ollama.py (client), scoring.py, experiment.py, report.py
prompts/     triage/v0_vague ... v3_fewshot (edit these; create v4_mine.txt for your own)
data/        triage_dev (12 emails), triage_holdout (8, keep hidden until the end), fewshot_examples.json
results/     raw graded outputs (generated)      reports/  your evidence pack (generated)
```

## Known limits (read these)
- Small test sets (12 dev, 8 holdout). One email is a big slice of the score. Use the numbers as evidence of *patterns*, not statistical proof. M12 and M21 cover proper evaluation.
- Results depend on your hardware and Ollama version. Two trainees can see different numbers, and that is a lesson in itself.
- Laptop speeds are not server speeds. The cost maths in notebook 00 teaches the method, not a price quote.
