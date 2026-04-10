from langsmith import Client


def get_or_create_dataset(client: Client, dataset_name: str, examples: list):
    """Create a LangSmith dataset if it doesn't exist, otherwise reuse it."""
    if not client.has_dataset(dataset_name=dataset_name):
        print(f"Creating dataset '{dataset_name}'...")
        dataset = client.create_dataset(dataset_name=dataset_name)
        client.create_examples(
            inputs=[e["inputs"] for e in examples],
            outputs=[e["outputs"] for e in examples],
            dataset_id=dataset.id,
        )
    else:
        print(f"Using existing dataset '{dataset_name}'")
