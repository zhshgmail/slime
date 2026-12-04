#!/usr/bin/env python3
"""Read the actual input files, Slime traces, optimizer log and native save."""
import hashlib
import json
from pathlib import Path
import random
import re
import sys


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def inputs(model, data):
    import pyarrow.parquet as pq
    w = json.loads(Path(__file__).with_name("workload.json").read_text())
    m = w["model"]
    files = {}
    for root, items in [(model, [m["weights"], *m["tokenizerFiles"], *m["configurationFiles"]]),
                        (data, w["dataset"]["files"])]:
        for item in items:
            path = root / item["name"]
            if path.stat().st_size != item["bytes"] or sha(path) != item["sha256"]:
                raise ValueError(f"input mismatch: {path}")
            files[item["name"]] = item["sha256"]
    for split in ("test", "train"):
        table = pq.ParquetFile(data / (split + ".parquet"))
        if not {"messages", "label"}.issubset(table.schema_arrow.names):
            raise ValueError(f"invalid {split} schema")
        files[split + "_rows"] = table.metadata.num_rows
    if files["test_rows"] != 1319:
        raise ValueError("expected all 1319 test questions")
    return files


def checkpoint(root, step):
    import torch
    tracker = root / "latest_checkpointed_iteration.txt"
    if not tracker.is_file():
        raise FileNotFoundError(tracker)
    d = root / f"iter_{step:07}"
    cursor = root / f"rollout/global_dataset_state_dict_{step}.pt"
    common = torch.load(d / "common.pt", map_location="cpu", weights_only=False)
    ds = torch.load(cursor, map_location="cpu", weights_only=False)
    n = step + 1
    actual = [ds[k] for k in ("epoch_id", "sample_offset", "sample_group_index", "sample_index")]
    assert actual == [0, 8*n, 8*n, 32*n], actual
    assert common["iteration"] == step
    assert common["opt_param_scheduler"]["num_steps"] == n*32
    assert (d / ".metadata").is_file() and list(d.glob("*.distcp"))
    files = [p for p in d.rglob("*") if p.is_file()] + [cursor]
    return {"iteration": step, "cursor": actual, "scheduler_samples": n*32,
            "files": {str(p.relative_to(root)): sha(p) for p in sorted(files)}}


def result(arm, out, model, data):
    import pyarrow.parquet as pq
    import torch
    from transformers import AutoTokenizer
    from slime.rollout.rm_hub.math_utils import grade_answer_verl

    start = {"continuous": 0, "resume": 10}[arm]
    log = (out / "train.log").read_text()
    commits = re.findall(r"GRPO optimizer committed rollout=(\d+) step=(\d+) samples=(\d+) scheduler=(\d+)", log)
    expected = [(i, 0, 32, 32*(i+1)) for i in range(start, 20)]
    assert [tuple(map(int, row)) for row in commits] == expected, commits
    tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True)
    metrics = {}
    def grade(split, step, indices, count, prefix):
        trace = torch.load(out / f"traces/{prefix}{step}.pt", map_location="cpu", weights_only=False)
        assert trace["rollout_id"] == step and len(trace["samples"]) == count
        correct = 0
        for i, sample in enumerate(trace["samples"]):
            position = i if prefix else step*32+i
            assert sample["index"] == position
            if not prefix:
                assert sample["group_index"] == position//4
            row = split[indices[i]]
            prompt = tokenizer.apply_chat_template(row["messages"], tokenize=False, add_generation_prompt=True)
            assert (sample["prompt"], sample["label"]) == (prompt, row["label"])
            score = int(grade_answer_verl(sample["response"], sample["label"]))
            assert score == sample["reward"]
            correct += score
        return correct
    test = pq.read_table(data / "test.parquet").to_pylist()
    assert len(test) == 1319
    for step in ([0,19] if start == 0 else [19]):
        metrics[f"eval_{step}"] = grade(test, step, range(len(test)), 1319, "eval_")
    train = pq.read_table(data / "train.parquet").to_pylist()
    indices = list(range(len(train)))
    random.Random(42).shuffle(indices)
    metrics["training_correct"] = [grade(train, step, [indices[step*8+i//4] for i in range(32)], 32, "")
                                   for step in range(start,20)]
    states = {str(s): checkpoint(out / "checkpoints", s) for s in ([9,19] if start == 0 else [19])}
    if start:
        assert json.loads((out / "own9.json").read_text()) == checkpoint(out.parent/"continuous/checkpoints", 9)
    return {"arm": arm, "commits": expected, "gsm8k": metrics, "checkpoint_states": states}


if __name__ == "__main__":
    cmd, *args = sys.argv[1:]
    if cmd == "inputs":
        report = inputs(*map(Path,args))
    elif cmd == "own9":
        report = checkpoint(Path(args[0]), 9)
    elif cmd == "result":
        report = result(args[0], *map(Path,args[1:]))
    else:
        raise SystemExit("expected inputs, own9 or result")
    print(json.dumps(report, indent=2))
