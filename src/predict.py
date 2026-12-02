"""Command-line interface for the multi-task review analyzer."""

from __future__ import annotations

import argparse
import json

from src.inference import analyze_review


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze an English product review")
    parser.add_argument("text", help="Review text in English")
    arguments = parser.parse_args()
    print(json.dumps(analyze_review(arguments.text), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

