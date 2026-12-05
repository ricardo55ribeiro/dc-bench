"""Measure exposure to the original ReSum overwrite rule without inference.

Usage: python audit_resum_exposure.py --data /path/to/dc-bench-dataset
The input must be the released *_release_mem.jsonl files. No output text from
historical observations is printed. The audit reproduces only the published
raw-tail fold schedule; it does not estimate accuracy changes.
"""
from collections import Counter
from dataclasses import dataclass
import argparse
import json
from pathlib import Path

DOMAINS = ('northwind', 'railplan', 'tabletop', 'gatefold', 'carousel',
           'deskflow', 'pocketflow', 'retaildesk')
TRIGGER = 4000


@dataclass(frozen=True)
class Trace:
    folds: tuple[str, ...]
    tail: str


def trace(steps):
    """Recreate exactly the raw segments passed to the legacy writer."""
    tail = ''
    folds = []
    for s in steps:
        text = f"> {s['action']}\n\n{s['text']}"
        tail = (tail + '\n\n' + text).strip()
        if len(tail) // 3 > TRIGGER:
            folds.append(tail)
            tail = ''
    return Trace(tuple(folds), tail)


def classify(case):
    a, b = (trace(case['arms'][arm]) for arm in 'AB')
    # The task and the current decision observation are shared within a pair
    # Identical final writer inputs and tails imply identical final memory
    # for a deterministic writer, even if an earlier folded prefix differed
    collision = (len(a.folds) >= 1 and len(b.folds) >= 1 and
                 a.folds[-1] == b.folds[-1] and a.tail == b.tail and
                 a.folds[:-1] != b.folds[:-1])
    return Counter({'pairs': 1, 'arms': 2,
                    'arms_with_two_or_more_folds': int(len(a.folds) >= 2) + int(len(b.folds) >= 2),
                    'pairs_with_any_second_fold': int(len(a.folds) >= 2 or len(b.folds) >= 2),
                    'pairs_with_identical_final_writer_input_and_tail_but_different_folded_prefix': int(collision)})


def jsonl(path):
    with path.open(encoding='utf-8') as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def audit(root, domains):
    all_counts = Counter()
    by_domain = {}
    for domain in domains:
        file = root / domain / f'{domain}_release_mem.jsonl'
        if not file.is_file():
            raise FileNotFoundError(file)
        seen = set()
        counts = Counter()
        for case in jsonl(file):
            pid = case['pair_id']
            if pid in seen:
                raise ValueError(f'{file}: duplicate pair {pid}')
            seen.add(pid)
            counts.update(classify(case))
        if not seen:
            raise ValueError(f'{file}: empty dataset')
        by_domain[domain] = dict(counts)
        all_counts.update(counts)
    return {'domains': by_domain, 'total': dict(all_counts),
            'trigger_estimated_tokens': TRIGGER,
            'interpretation': 'Exposure and deterministic-input collision counts, not measured accuracy loss'}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--data', type=Path, required=True)
    ap.add_argument('--domains', nargs='+', choices=DOMAINS, default=DOMAINS)
    a = ap.parse_args()
    print(json.dumps(audit(a.data, a.domains), indent=2))


if __name__ == '__main__':
    main()
