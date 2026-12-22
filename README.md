# AgentMemory Lab

A local sample app for comparing a bounded **short term memory (STM)** conversation window with **long term memory (LTM)** retrieval across installed Ollama models. It uses only Python's standard library and SQLite FTS5.

## Requirements

- Python 3.10+
- Ollama running locally with at least one downloaded model (`ollama list`)

On this Mac, `llama3.1:8b` and `mistral:latest` were detected. Start the Ollama app or run `ollama serve` if the service is stopped.

## Interactive app

```sh
cd /Users/adarshpandey/Developer/OpenSource/AgentMemory
python3 server.py
```

Open [http://127.0.0.1:8765](http://127.0.0.1:8765). Choose a model and mode, tell it a fact, add several unrelated turns, then ask for the fact. Use **New chat** when changing conditions so both modes start with a fresh session. The inspector shows what LTM retrieved and every saved episode. Episodes contain the user's message, the agent's reply, and a timestamp in `memory.db`. Refreshing the page or restarting the server restores the last browser session.

## Repeatable benchmark

```sh
python3 experiment.py --models llama3.1:8b mistral:latest
```

This runs four fact-recall cases in each mode for each model and saves `results.json`. For a quick check, run `python3 experiment.py --models llama3.1:8b --cases 1`. Adjust `--history-turns` (0–6) to vary the STM window. The fact is followed by six unrelated user turns. Both conditions receive the same recent turns and question; LTM additionally searches previously stored user messages and adds the top three matches. Answers are scored for the expected word and include the full response for inspection.

### Sample result on this Mac

With a three-turn window and all four cases (December 22, 2026):

| Model | STM correct | LTM correct |
| --- | ---: | ---: |
| `llama3.1:8b` | 0/4 | 4/4 |
| `mistral:latest` | 0/4 | 4/4 |

The complete local run, including each model response and retrieved message, is in `results.json` after running the benchmark. Results may vary between runs.

**Interpretation:** This tests delayed retrieval, not the model's maximum context size. The app deliberately limits recent history by turns, and SQLite full-text search supplies durable episodic memory. Retrieval searches only the user's messages, so an incorrect agent reply cannot become a retrieved fact. Retrieval is lexical, so paraphrases without overlapping words may fail. The benchmark is small and meant as a transparent sample, not a statistical model ranking. No cloud service or API key is used.

## Procedural memory: skills

Switch **Procedural memory** to **Skills on** in the app and ask for a handoff or incident triage. The agent selects a matching procedure from the JSON files in [`skills/`](skills/), adds its instructions to the model request, and shows the selected skill in the inspector. These skill files persist independently of chat sessions. You can edit or add a JSON file with `name`, `description`, `triggers`, and `instructions`, then send a new request; the server reads skills on each turn.

To compare the same requests with skills off and on:

```sh
python3 procedural_experiment.py --models llama3.1:8b mistral:latest
```

The output in `procedural_results.json` records the selected skill, full response, whether it followed the skill's four-line structure, and whether required facts were present. Skill selection currently uses exact trigger words, so related wording without a trigger will not activate a procedure.

In the sample run on this Mac, both `llama3.1:8b` and `mistral:latest` followed 0/2 specified structures with skills off and 2/2 with skills on. These cases demonstrate procedure selection and application; they do not measure skill quality beyond the checked format and facts.
