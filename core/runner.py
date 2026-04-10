import os
import json
import importlib.util
from typing import Any, Dict

import yaml
from langchain_openai import ChatOpenAI
from dotenv import load_dotenv

load_dotenv()


def load_config(config_path: str) -> dict:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_prompt(prompt_file: str) -> str:
    with open(prompt_file, "r", encoding="utf-8") as f:
        return f.read()


def load_static_vars(prompt_vars: dict) -> dict:
    """Load prompt_vars from config. If a value ends with .json, load the file contents as a string."""
    result = {}
    for key, value in prompt_vars.items():
        if isinstance(value, str) and value.endswith(".json"):
            with open(value, "r", encoding="utf-8") as f:
                result[key] = f.read()
        else:
            result[key] = value
    return result


def load_tools(tools_file: str) -> list:
    """Dynamically import a Python file and return its TOOLS list."""
    spec = importlib.util.spec_from_file_location("tools_module", tools_file)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.TOOLS


def load_examples(examples_file: str) -> list:
    """Dynamically import a Python file and return its examples list."""
    spec = importlib.util.spec_from_file_location("examples_module", examples_file)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.examples


def build_target(config: dict):
    """
    Returns a callable (inputs -> outputs) that LangSmith evaluate() will call per example.
    """
    prompt_template = load_prompt(config["prompt_file"])
    static_vars = load_static_vars(config.get("prompt_vars", {}))
    model_name = config.get("model", "gpt-4o-mini")
    temperature = config.get("temperature", 0)
    eval_mode = config["eval_mode"]

    tools = None
    if eval_mode == "tool_routing":
        tools = load_tools(config["tools_file"])

    def target(inputs: Dict[str, Any]) -> Dict[str, Any]:
        # Merge static vars with per-example inputs for prompt formatting
        # Stringify any dict/list values so .format() works
        format_vars = {}
        for k, v in {**static_vars, **inputs}.items():
            format_vars[k] = json.dumps(v) if isinstance(v, (dict, list)) else v

        formatted_prompt = prompt_template.format(**format_vars)

        # Build LLM
        llm = ChatOpenAI(model=model_name, temperature=temperature)
        if tools:
            llm = llm.bind_tools(tools)

        user_msg = inputs.get("user_message", "")
        messages = [
            ("system", formatted_prompt),
            ("user", user_msg),
        ]

        result = llm.invoke(messages)

        if eval_mode == "tool_routing":
            reasoning = result.content if result.content else ""
            if result.tool_calls:
                selected_tool = result.tool_calls[0]["name"]
                tool_args = result.tool_calls[0]["args"]
            else:
                selected_tool = "no_tool"
                tool_args = {}
            return {
                "actual_tool": selected_tool,
                "arguments": tool_args,
                "reasoning": reasoning,
            }
        else:
            # llm_judge mode — just return the text response
            return {"response": result.content}

    return target
