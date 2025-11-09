import json


def format_json_file(file_path):
    """
    Load a JSON file and reformat it with 4-space indentation.

    Args:
        file_path (str): Path to the JSON file
    """
    with open(file_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    with open(file_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=4, ensure_ascii=False)


if __name__ == "__main__":
    # Example usage
    format_json_file(
        "/Users/huangbo/BoCode/Project-LaMAS/llm-multi-agent-backend/agents/routing_agent/tests/test.json"
    )
