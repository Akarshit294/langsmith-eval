import json
from langchain_openai import ChatOpenAI


def build_llm_judge(judge_prompt_file: str, judge_model: str = "gpt-4o"):
    """
    Returns an evaluator function that uses an LLM to grade responses.

    The judge prompt file should contain a prompt with these placeholders:
      {user_message}, {inputs}, {response}, {reference}
    """
    with open(judge_prompt_file, "r", encoding="utf-8") as f:
        judge_template = f.read()

    def llm_judge_evaluator(run, example) -> dict:
        if not run.outputs:
            return {"key": "llm_judge", "score": 0, "comment": f"Run failed. Error: {run.error}"}

        response = run.outputs.get("response", "")
        reference = example.outputs.get("reference", "")
        user_message = example.inputs.get("user_message", "")

        judge_prompt = judge_template.format(
            user_message=user_message,
            inputs=json.dumps(example.inputs, indent=2),
            response=response,
            reference=reference,
        )

        judge_llm = ChatOpenAI(model=judge_model, temperature=0)
        grade = judge_llm.invoke(judge_prompt).content

        score = 1 if "1" in grade else 0
        return {"key": "llm_judge", "score": score, "comment": f"Judge: {grade}"}

    return llm_judge_evaluator
