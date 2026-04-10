def tool_accuracy_evaluator(run, example) -> dict:
    """Checks if the LLM picked the correct tool (exact match)."""
    if not run.outputs:
        return {
            "key": "tool_accuracy",
            "score": 0,
            "comment": f"Run failed. Error: {run.error}",
        }

    predicted = run.outputs.get("actual_tool")
    expected = example.outputs.get("expected_tool")
    score = 1 if predicted == expected else 0

    return {
        "key": "tool_accuracy",
        "score": score,
        "comment": f"Expected: {expected} | Got: {predicted}",
    }
