"""Print the first prompt and scored options of each task in a lettered bundle (stdlib only, python 3.6+).

  python3 rq41/ops/show_lettered_prompts.py BUNDLE_FOLDER

Use it to eyeball the exact text the model is asked to continue, after a dry run or a real job.
"""
import json
import sys


def main():
    folder = sys.argv[1]
    shown = set()
    with open(folder + "/records.jsonl", encoding="utf-8") as stream:
        for line in stream:
            record = json.loads(line)
            if record["task"] in shown:
                continue
            shown.add(record["task"])
            print("=" * 72)
            print("{} question {} (gold {})".format(record["task"], record["example_id"],
                                                   "ABCDE"[record["gold"]["index"]]))
            print("-" * 72)
            print(record["arguments"][0][0])
            print("-" * 72)
            print("scored continuations: {}".format([a[1] for a in record["arguments"]]))
    print("=" * 72)


if __name__ == "__main__":
    main()
