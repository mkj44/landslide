"""Compare LLM prompt strategies on a saved research alert."""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.llm.explanations import DISCLAIMER, PROMPTS, evaluate_explanation, generate_explanation


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("alert", type=Path, help="Saved alert JSON")
    parser.add_argument("--model", default="gpt-4o-mini")
    parser.add_argument("--strategy", choices=[*PROMPTS, "compare"], default="compare")
    parser.add_argument("--output", type=Path, help="Optional report path")
    args = parser.parse_args()
    alert = json.loads(args.alert.read_text())
    strategies = list(PROMPTS) if args.strategy == "compare" else [args.strategy]
    report = {"disclaimer": DISCLAIMER, "model": args.model, "results": {}}
    for strategy in strategies:
        output = generate_explanation(alert, strategy, args.model)
        report["results"][strategy] = {
            "explanation": output,
            "evaluation": evaluate_explanation(output, alert),
        }
    rendered = json.dumps(report, indent=2)
    if args.output:
        args.output.write_text(rendered + "\n")
    print(rendered)


if __name__ == "__main__":
    main()
