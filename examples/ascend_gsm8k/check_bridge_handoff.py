"""Verify optimizer updates and per-response serving weight versions in the single-card Bridge example."""
import argparse
import ast
import json
import math
import re
from pathlib import Path

from compare_resume import indexed, split_tokens


SCHEDULES = {"bridge2": range(2), "bridge20": range(20), "bridge-resume9": range(10, 20)}


def read_steps(text, expected_steps=range(2)):
    text = re.sub(r'\x1b\[[0-9;]*[A-Za-z]', '', text)
    steps = []
    for number, fields in re.findall(r'model\.py:\d+ - step (\d+): (\{[^\n]*\})', text):
        # TransformerEngineNPU logs the norm as a scalar tensor. Keep the rest
        # of the record subject to the same literal-only parser.
        fields = re.sub(
            r"('train/grad_norm': )tensor\(([-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?), device='npu:\d+'\)",
            r"\1\2",
            fields,
        )
        row = ast.literal_eval(fields)
        step = int(number)
        if row['train/step'] != step or row['train/global_batch_size'] != 32:
            raise ValueError(f'inconsistent step {step}')
        loss, grad = row['train/loss'], row['train/grad_norm']
        if not all(type(value) in (int, float) and math.isfinite(value) for value in (loss, grad)) or grad <= 0:
            raise ValueError(f'invalid training metrics at step {step}')
        steps.append(dict(step=step, loss=loss, gradient_norm=grad))
    actual_steps = [row['step'] for row in steps]
    if actual_steps != list(expected_steps):
        raise ValueError(f'expected optimizer steps {list(expected_steps)}, got {actual_steps}')
    return steps


def check_handoff(stage, schedule="bridge2"):
    steps = read_steps((stage / "train.log").read_text(errors="replace"), SCHEDULES[schedule])
    # The independent serving process starts at version 1 after loading its actor.
    for version, metrics in enumerate(steps, start=1):
        step = metrics["step"]
        expected_version = str(version)
        samples = indexed(stage, step)
        generated_tokens = 0
        for index, sample in samples.items():
            _, response, _ = split_tokens(sample)
            if not response or sample["weight_versions"] != [expected_version]:
                raise ValueError(f"rollout {step}, sample {index}: expected generated tokens from version {expected_version}")
            generated_tokens += len(response)
        metrics.update(responses=len(samples), generated_tokens=generated_tokens, weight_version=expected_version)
    return steps


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", type=Path, help="original stage directory containing train.log and traces/")
    parser.add_argument("--schedule", choices=SCHEDULES, default="bridge2")
    args = parser.parse_args()
    print(json.dumps(check_handoff(args.stage, args.schedule), allow_nan=False, indent=2))
