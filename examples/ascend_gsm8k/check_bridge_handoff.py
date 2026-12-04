"""Verify the two optimizer updates and serving weight versions in a bridge2 run."""
import argparse
import ast
import json
import math
import re
from pathlib import Path

from compare_resume import indexed, split_tokens


def read_steps(text):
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
    if [row['step'] for row in steps] != [0, 1]:
        raise ValueError(f'expected exactly optimizer steps 0 and 1, got {steps}')
    return steps


def check_handoff(stage):
    steps = read_steps((stage / "train.log").read_text(errors="replace"))
    for metrics in steps:
        step = metrics["step"]
        expected_version = str(step + 1)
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
    parser.add_argument("stage", type=Path, help="bridge2 directory containing train.log and traces/")
    print(json.dumps(check_handoff(parser.parse_args().stage), allow_nan=False, indent=2))
