"""Compare the saved train20 and resume9 training responses from this example."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
from statistics import median

import torch


def indexed(stage, step):
    path = stage / "traces" / f"rollout-{step}.pt"
    trace = torch.load(path, weights_only=True, map_location="cpu")
    rows = trace["samples"]
    if type(trace["rollout_id"]) is not int or any(type(row["index"]) is not int for row in rows):
        raise ValueError(f"{path}: rollout and sample IDs must be integers")
    samples = {row["index"]: row for row in rows}
    expected = set(range(step * 32, (step + 1) * 32))
    if trace["rollout_id"] != step or len(rows) != 32 or samples.keys() != expected:
        raise ValueError(f"{path}: expected 32 distinct sample IDs from rollout {step}")
    return samples


def split_tokens(row):
    tokens = row["tokens"]
    length = row["response_length"]
    logprobs = row["rollout_log_probs"]
    if not 0 <= length <= len(tokens) or len(logprobs) != length:
        raise ValueError(f"Invalid token or logprob count for sample {row['index']}")
    if not all(math.isfinite(p) for p in logprobs):
        raise ValueError(f"Nonfinite logprob for sample {row['index']}")
    start = len(tokens) - length
    return tokens[:start], tokens[start:], logprobs


def compare_step(continuous, resumed, step):
    left = indexed(continuous, step)
    right = indexed(resumed, step)
    counts = Counter()
    prefixes = []
    max_logprob_delta = None
    first_difference = None
    for index in sorted(left):
        a, b = left[index], right[index]
        prompt_a, tokens_a, probs_a = split_tokens(a)
        prompt_b, tokens_b, probs_b = split_tokens(b)
        same_input = prompt_a == prompt_b and all(
            a[key] == b[key] for key in ("group_index", "prompt", "label")
        )
        if not same_input:
            counts["input_mismatches"] += 1
            continue
        counts["paired"] += 1
        counts["equal_rewards"] += int(a["reward"] == b["reward"])
        common = 0
        for token_a, token_b, p, q in zip(tokens_a, tokens_b, probs_a, probs_b):
            if token_a != token_b:
                break
            delta = abs(p - q)
            max_logprob_delta = delta if max_logprob_delta is None else max(max_logprob_delta, delta)
            counts["identical_prefix_logprobs"] += int(p == q)
            common += 1
        prefixes.append(common)
        exact = common == len(tokens_a) == len(tokens_b)
        counts["equal_responses"] += int(exact)
        counts["first_token_differs"] += int(bool(tokens_a and tokens_b) and common == 0)
        if not exact and first_difference is None:
            first_difference = {"sample_id": index, "response_token_offset": common}
    return {
        "step": step,
        "input_mismatches": counts["input_mismatches"],
        "paired": counts["paired"],
        "equal_responses": counts["equal_responses"],
        "equal_rewards": counts["equal_rewards"],
        "first_token_differs": counts["first_token_differs"],
        "matched_prefix_tokens": sum(prefixes),
        "median_matched_prefix_tokens": median(prefixes) if prefixes else None,
        "identical_prefix_logprobs": counts["identical_prefix_logprobs"],
        "max_abs_prefix_logprob_difference": max_logprob_delta,
        "first_difference_by_sample_id": first_difference,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("continuous", type=Path, help="train20 output directory")
    parser.add_argument("resumed", type=Path, help="resume9 output directory")
    args = parser.parse_args()
    result = [compare_step(args.continuous, args.resumed, step) for step in range(10, 20)]
    print(json.dumps(result, indent=2, allow_nan=False))
