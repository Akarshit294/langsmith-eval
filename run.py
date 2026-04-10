import argparse

from langsmith import Client
from langsmith.evaluation import evaluate

from core.runner import load_config, load_examples, build_target
from core.dataset import get_or_create_dataset
from evaluators.tool_accuracy import tool_accuracy_evaluator
from evaluators.llm_judge import build_llm_judge


def main():
    parser = argparse.ArgumentParser(description="Run LangSmith evaluations from a YAML config.")
    parser.add_argument("--config", required=True, help="Path to YAML config file")
    args = parser.parse_args()

    # Load config
    config = load_config(args.config)
    dataset_name = config["dataset_name"]
    eval_mode = config["eval_mode"]
    prefix = config.get("experiment_prefix", "eval")

    # Load examples and ensure dataset exists
    examples = load_examples(config["examples_file"])
    client = Client()
    get_or_create_dataset(client, dataset_name, examples)

    # Build the target function
    target = build_target(config)

    # Pick evaluator
    if eval_mode == "tool_routing":
        evaluators = [tool_accuracy_evaluator]
    elif eval_mode == "llm_judge":
        judge_prompt = config.get("judge_prompt_file")
        judge_model = config.get("judge_model", "gpt-4o")
        if not judge_prompt:
            raise ValueError("llm_judge mode requires 'judge_prompt_file' in config")
        evaluators = [build_llm_judge(judge_prompt, judge_model)]
    else:
        raise ValueError(f"Unknown eval_mode: {eval_mode}")

    # Run
    print(f"Running evaluation: {config.get('name', dataset_name)} [{eval_mode}]")
    evaluate(
        target,
        data=dataset_name,
        evaluators=evaluators,
        experiment_prefix=prefix,
    )


if __name__ == "__main__":
    main()
