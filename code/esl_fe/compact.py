"""Read accepted steps recorded by the thermal or coupled integrator."""
import json


def read_history(folder):
    with (folder / 'history.jsonl').open(encoding='utf8') as stream:
        return [json.loads(line) for line in stream if line.strip()]
