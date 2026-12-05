"""Join structural collision cases to published ReSum L2 prompts and scores."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
from audit_resum_exposure import DOMAINS, classify, jsonl


def paired(path):
    # Match the release analysis convention: later retries replace earlier rows
    rows = {r['arm_id']: r for r in jsonl(path)}
    by_pair = {}
    for r in rows.values():
        arm = r['arm']
        if arm not in ('A', 'B'):
            raise ValueError(f'{path}: unexpected arm {arm!r}')
        p = by_pair.setdefault(r['pair_id'], {})
        if arm in p:
            raise ValueError(f'{path}: duplicate pair/arm')
        p[arm] = r
    if any(set(p) != {'A', 'B'} for p in by_pair.values()):
        raise ValueError(f'{path}: incomplete pair')
    return by_pair


def analyze(root, domains=DOMAINS):
    all_counts = Counter()
    details = {}
    manifest = {}
    for d in domains:
        prefix = root / d / f'{d}_release'
        mem = Path(f'{prefix}_mem.jsonl')
        prompts = Path(f'{prefix}_resum_arms.jsonl')
        results = root / d / 'results' / f'{d}_release_resum_arms_reason.jsonl'
        inputs = paired(prompts)
        scored = paired(results)
        cases = {}
        for c in jsonl(mem):
            if c['pair_id'] in cases:
                raise ValueError(f'{mem}: duplicate pair')
            cases[c['pair_id']] = c
        if not cases or set(cases) != set(inputs) or set(cases) != set(scored):
            raise ValueError(f'{d}: pair coverage mismatch (mem={len(cases)}, prompts={len(inputs)}, results={len(scored)})')
        counts = Counter(dict.fromkeys(('pairs', 'published_pair_success', 'structural_collisions', 'structural_collision_pair_success', 'identical_published_prompts', 'identical_published_prompt_pair_success', 'identical_published_prompts_in_structural_subset', 'identical_published_prompts_in_structural_subset_pair_success', 'identical_published_prompts_with_disjoint_correct_sets'), 0))
        for pid, c in cases.items():
            a, b = (inputs[pid][t] for t in 'AB')
            ra, rb = (scored[pid][t] for t in 'AB')
            for p, r in ((a, ra), (b, rb)):
                if p['arm_id'] != r['arm_id'] or set(p['correct']) != set(r['correct_set']):
                    raise ValueError(f'{d}/{pid}: prompt/result mismatch')
                if not isinstance(r['correct'], bool):
                    raise ValueError(f'{d}/{pid}: invalid correct field')
                if r['correct'] != (r['predicted'] in p['correct']):
                    raise ValueError(f'{d}/{pid}: score disagrees with prediction')
            success = ra['correct'] and rb['correct']
            collision = bool(classify(c)['pairs_with_identical_final_writer_input_and_tail_but_different_folded_prefix'])
            identical = a['prompt'] == b['prompt']
            # Native action formats may use a mapping; the emitted option strings matter
            aa = a.get('answer_map')
            ab = b.get('answer_map')
            same_options = list(aa if aa else a['action_set']) == list(ab if ab else b['action_set'])
            actual_a = {k for k, v in aa.items() if v in a['correct']} if aa else set(a['correct'])
            actual_b = {k for k, v in ab.items() if v in b['correct']} if ab else set(b['correct'])
            disjoint = actual_a.isdisjoint(actual_b)
            # Count full prompt equality only with the same constrained decoding options
            identical = identical and same_options
            counts['pairs'] += 1
            counts['published_pair_success'] += success
            counts['structural_collisions'] += collision
            counts['structural_collision_pair_success'] += collision and success
            counts['identical_published_prompts'] += identical
            counts['identical_published_prompt_pair_success'] += identical and success
            counts['identical_published_prompts_in_structural_subset'] += identical and collision
            counts['identical_published_prompts_in_structural_subset_pair_success'] += identical and collision and success
            counts['identical_published_prompts_with_disjoint_correct_sets'] += identical and disjoint
        details[d] = dict(counts)
        all_counts.update(counts)
        for path in (mem, prompts, results):
            h = hashlib.sha256()
            with path.open('rb') as f:
                for block in iter(lambda: f.read(1024 * 1024), b''):
                    h.update(block)
            manifest[str(path.relative_to(root)).replace('\\', '/')] = h.hexdigest()
    return {'domains': details, 'total': dict(all_counts), 'sha256': manifest,
            'interpretation': 'Released legacy prompts and outcomes only; not a corrected-model rerun'}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', type=Path, required=True)
    p.add_argument('--domains', nargs='+', choices=DOMAINS, default=DOMAINS)
    a = p.parse_args()
    print(json.dumps(analyze(a.data, a.domains), indent=2))


if __name__ == '__main__':
    main()
