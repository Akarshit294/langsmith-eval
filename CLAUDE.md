# LangSmith Prompt Evaluator

A general-purpose CLI tool for testing and evaluating LLM prompts using [LangSmith](https://smith.langchain.com/). You provide a **prompt**, **examples**, and a **YAML config** — the tool runs evaluations and reports results in LangSmith.

---

## Project Structure

```
├── run.py                   # CLI entry point
├── .env                     # API keys (OpenAI + LangSmith)
├── configs/                 # YAML config files (one per test suite)
├── prompts/                 # Prompt text files and judge prompts
├── data/                    # Static data files (JSON) referenced by prompts
├── core/
│   ├── runner.py            # Loads config, builds LLM chain, invokes model
│   └── dataset.py           # Creates/reuses LangSmith datasets
└── evaluators/
    ├── tool_accuracy.py     # Exact-match evaluator for tool routing
    └── llm_judge.py         # LLM-as-judge evaluator for free-text responses
```

---

## How It Works

1. You write a **YAML config** that points to your prompt, examples, and settings.
2. `run.py` reads the config, creates a LangSmith dataset from your examples, and runs each example through your prompt + LLM.
3. An **evaluator** scores each result (exact tool match or LLM judge).
4. Results appear in your LangSmith dashboard.

---

## Setup

### 1. Install dependencies

```bash
pip install langchain-openai langsmith python-dotenv pyyaml pydantic
```

### 2. Configure `.env`

```env
OPENAI_API_KEY=sk-...
LANGCHAIN_TRACING_V2=true
LANGCHAIN_API_KEY=lsv2_pt_...
LANGCHAIN_PROJECT=My-Project-Name
```

---

## Evaluation Modes

There are **two eval modes**, set via `eval_mode` in the config.

### Mode 1: `tool_routing`

Tests whether the LLM picks the **correct tool** given a prompt and user message.

- The prompt is sent as a system message with tools bound to the LLM.
- The evaluator does an **exact string match** on the tool name the LLM selects vs. `expected_tool` in the example outputs.
- Requires a `tools_file` (Python file exporting a `TOOLS` list).

### Mode 2: `llm_judge`

Tests whether the LLM's **free-text response** is good, graded by a second LLM.

- The prompt is sent as a system message, the LLM generates a text response.
- A **judge LLM** (e.g., GPT-4o) scores the response using a judge prompt you provide.
- Requires a `judge_prompt_file` (text file with grading rubric).

---

## Running an Evaluation

```bash
python run.py --config configs/my_test.yaml
```

---

## Config File Reference

A YAML file in `configs/` controls everything. All file paths are relative to the project root.

```yaml
# --- Required ---
name: "Human-readable name for this test"
dataset_name: "LangSmith dataset name (created if it doesn't exist)"
eval_mode: "tool_routing"          # or "llm_judge"
prompt_file: "prompts/my_prompt.txt"
examples_file: "examples/my_examples.py"

# --- Model settings ---
model: "gpt-4o-mini"               # any OpenAI model (default: gpt-4o-mini)
temperature: 0                      # default: 0

# --- For tool_routing mode ---
tools_file: "tools/my_tools.py"    # Python file exporting TOOLS list

# --- For llm_judge mode ---
judge_prompt_file: "prompts/judge.txt"  # grading rubric prompt
judge_model: "gpt-4o"                    # model for the judge (default: gpt-4o)

# --- Optional ---
experiment_prefix: "v1"            # prefix for LangSmith experiment name

# --- Static prompt variables ---
# Injected into every prompt via Python .format().
# Values ending in .json are loaded as file contents.
prompt_vars:
  company_name: "Acme Corp"
  knowledge_base: "data/kb.json"   # file contents loaded as string
```

---

## Writing a Prompt File

A plain `.txt` file. Use `{variable_name}` for placeholders.

Variables come from **two sources** (merged together):
- **Static**: `prompt_vars` in the YAML config (same for every example).
- **Per-example**: keys in each example's `inputs` dict (vary per test case).

Example prompt (`prompts/my_prompt.txt`):
```
You are a helpful assistant for {company_name}.

User question: {user_message}
Current context: {context}
```

Where `company_name` comes from `prompt_vars` and `user_message`/`context` come from each example's inputs.

**Important**: Every `{placeholder}` in your prompt must have a matching key in either `prompt_vars` or the example inputs. Unmatched braces will cause a KeyError.

---

## Writing Examples

A Python file that exports a list called `examples`. Each example has `inputs` and `outputs`.

### For `tool_routing` mode:

```python
# examples/my_examples.py
examples = [
    {
        "inputs": {
            "user_message": "Show me the dashboard",
            "context": "user is on homepage"
        },
        "outputs": {
            "expected_tool": "navigate"   # exact tool name to match
        }
    },
    {
        "inputs": {
            "user_message": "Hello!",
            "context": "user just joined"
        },
        "outputs": {
            "expected_tool": "greet"
        }
    },
]
```

### For `llm_judge` mode:

```python
# examples/my_examples.py
examples = [
    {
        "inputs": {
            "user_message": "What is your return policy?",
            "tool_output": {"name": "qa_agent", "answer": "30 day returns"}
        },
        "outputs": {
            "reference": "We offer a 30-day return policy on all items."
        }
    },
]
```

---

## Writing a Tools File (tool_routing only)

A Python file that exports a `TOOLS` list. Uses LangChain's `@tool` decorator and Pydantic schemas.

```python
# tools/my_tools.py
from langchain_core.tools import tool
from pydantic import BaseModel, Field

class NavigateInput(BaseModel):
    destination: str = Field(description="Page to navigate to")

@tool("navigate", args_schema=NavigateInput)
def navigate(destination: str):
    """Navigate to a page in the app."""
    return "mock_success"

class GreetInput(BaseModel):
    tone: str = Field(description="Greeting tone", enum=["formal", "casual"])

@tool("greet", args_schema=GreetInput)
def greet(tone: str):
    """Greet the user."""
    return "mock_success"

TOOLS = [navigate, greet]
```

The tools are **mock** — they just define the schema so the LLM knows what's available. The actual return value doesn't matter for evaluation.

---

## Writing a Judge Prompt (llm_judge only)

A plain `.txt` file with a grading rubric. Available placeholders:

| Placeholder | Source |
|---|---|
| `{user_message}` | `example.inputs["user_message"]` |
| `{inputs}` | Full inputs dict as JSON string |
| `{response}` | The LLM's actual response text |
| `{reference}` | `example.outputs["reference"]` |

The judge must output `1` (pass) or `0` (fail) somewhere in its response.

Example (`prompts/judge.txt`):
```
You are grading an AI assistant's response.

User said: "{user_message}"
Full context: {inputs}

Assistant response: "{response}"
Ideal response: "{reference}"

Criteria:
1. Is the response factually consistent with the context?
2. Is the tone natural and conversational?
3. Is it concise?

Output 1 (Pass) or 0 (Fail).
```

---

## Full Walkthrough: Adding a New Test

### Step 1: Write your prompt
Save it to `prompts/my_prompt.txt` with `{placeholders}` for dynamic values.

### Step 2: Write your examples
Save to `examples/my_examples.py` exporting an `examples` list.

### Step 3: (If tool_routing) Write your tools
Save to `tools/my_tools.py` exporting a `TOOLS` list.

### Step 3: (If llm_judge) Write your judge prompt
Save to `prompts/my_judge.txt` with the grading rubric.

### Step 4: Write your config
Save to `configs/my_test.yaml` pointing to all the above files.

### Step 5: Run
```bash
python run.py --config configs/my_test.yaml
```

### Step 6: View results
Open your [LangSmith dashboard](https://smith.langchain.com/) to see scores, reasoning, and traces.

---

## How Prompt Variables Work

The runner merges variables from two sources and calls `prompt_template.format(**merged_vars)`:

```
prompt_vars (from YAML config)     →  static, same for all examples
  +
example["inputs"] (per example)    →  dynamic, varies per test case
  =
merged_vars                        →  used to format the prompt
```

If a value is a **dict or list** (common in example inputs), it's auto-converted to a JSON string before formatting.

If a value in `prompt_vars` ends with `.json`, the **file contents** are loaded as a string.

---

## Dataset Behavior

- If a dataset with `dataset_name` **doesn't exist** in LangSmith, it's created and populated with your examples.
- If it **already exists**, it's reused as-is (examples are NOT updated).
- To re-create a dataset with new examples, either change `dataset_name` or delete the old one from the LangSmith UI.
