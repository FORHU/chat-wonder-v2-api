"""Export curated, persona-labelled inputs for an explicitly requested routing benchmark."""
import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--purpose", required=True, choices=["model-routing-benchmark"])
    parser.add_argument("--out", type=Path)
    parser.add_argument("--min-chars", type=int, default=40)
    args = parser.parse_args()
    samples = json.loads(Path(__file__).with_name("sample_queries.json").read_text(encoding="utf-8"))
    rows = [row for row in samples if row["source"].startswith("handwritten:")
            and row["persona"] and len(row["query"]) >= args.min_chars]
    payload = json.dumps(rows, indent=2, ensure_ascii=False)
    if args.out:
        args.out.write_text(payload + "\n", encoding="utf-8")
    else:
        print(payload)


if __name__ == "__main__":
    main()
