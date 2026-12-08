#!/usr/bin/env python3
"""Produce the six JCTs and factual comparison for the report and slides."""
import argparse
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load(path, workload, topology, scheduler):
    obj = json.loads(path.read_text())
    extra = obj['extra']
    expected = {'workload': workload+'-v1', 'topology': topology,
                'scheduler': scheduler, 'backend': 'ns3', 'npus': 16}
    for key, value in expected.items():
        if extra.get(key) != value:
            raise ValueError(f'{path}: {key} is {extra.get(key)!r}, expected {value!r}')
    if obj['raw']['npu_finish_count'] != 16:
        raise ValueError(f'{path}: incomplete rank count')
    if obj['message_size_detail']['training_steps'] != 1:
        raise ValueError(f'{path}: expected one step')
    return obj


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--paired', action='store_true', help='Use NCCL reruns from the same image')
    args = parser.parse_args()
    out = ROOT / 'results/ns3'
    rows = []
    for w in ('llm', 'moe'):
        for t in ('ring', 'torus', 'rail'):
            prefix = out / f'cadentflow-{w}-{t}'
            cf = load(
    prefix.parent / "cadentflow" / f"{w}-{t}.json",
    w, t, "cadentflow"
)
            nc = load(out / f'{"nccl-paired" if args.paired else "nccl"}-{w}-{t}.json', w, t, 'nccl')
            audit = json.loads(
    (prefix.parent / "cadentflow" / f"{w}-{t}.priorities.json").read_text()
)
            if sorted(a['rank'] for a in audit['ranks']) != list(range(16)):
                raise ValueError(f'{prefix}: invalid priority audit ranks')
            if cf['message_size_detail'] != nc['message_size_detail']:
                raise ValueError(f'{prefix}: mismatched workload payload/steps')
            jct, base = cf['jct_proxy_us'], nc['jct_proxy_us']
            rows.append({'workload': w+'-v1', 'topology': t, 'cadentflow_jct_us': jct,
                         'cadentflow_jct_ms': jct/1000, 'nccl_jct_us': base,
                         'jct_change_pct': 100*(jct-base)/base, 'normalized_jct': jct/base,
                         'cadentflow_exposed_comm_us': cf['metrics']['Exposed Communication Time (us)'],
                         'nccl_exposed_comm_us': nc['metrics']['Exposed Communication Time (us)'],
                         'independent_unequal_urgency_pairs_all_ranks': audit['independent_different_urgency_pairs_total']})
    with (out/'cadentflow-summary.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    text = ['# CadentFlow-inspired matrix results', '',
            'Backend: ns-3. One training step, 16 ranks. JCT is the shared runner’s maximum finish time.',
            'NCCL reference: ' + ('paired reruns' if args.paired else 'checked-in measurements (simulator revision equivalence not established)'), '',
            '| Workload | Topology | JCT (µs) — report | JCT (ms) — slides | NCCL (ms) | JCT change (%) | Independent unequal-priority pairs (all ranks) |',
            '|---|---|---:|---:|---:|---:|---:|']
    for r in rows:
        text.append(f"| {r['workload']} | {r['topology']} | {r['cadentflow_jct_us']:.1f} | {r['cadentflow_jct_ms']:.4f} | {r['nccl_jct_us']/1000:.4f} | {r['jct_change_pct']:+.3f} | {r['independent_unequal_urgency_pairs_all_ranks']} |")
    text += ['', '## Observed patterns', '']
    for w in ('llm-v1','moe-v1'):
        subset = [r for r in rows if r['workload']==w]
        lo, hi = min(subset,key=lambda r:r['cadentflow_jct_us']),max(subset,key=lambda r:r['cadentflow_jct_us'])
        gain = min(subset,key=lambda r:r['jct_change_pct'])
        text.append(f"- {w}: lowest absolute JCT on {lo['topology']} ({lo['cadentflow_jct_ms']:.4f} ms), highest on {hi['topology']} ({hi['cadentflow_jct_ms']:.4f} ms); lowest relative JCT change versus NCCL on {gain['topology']} ({gain['jct_change_pct']:+.3f}%).")
    if all(r['independent_unequal_urgency_pairs_all_ranks']==0 for r in rows):
        text.append('- The generated DAGs contain no dependency-independent positive-byte collective pairs of unequal urgency. This is a structural constraint on the opportunity for application-aware reordering, not a runtime queue measurement.')
    text += ['', 'Negative JCT change is an improvement; positive is a regression. Do not attribute a topology effect or a timing change to priority alone without checking the trace and the comparable reference run.']
    (out/'cadentflow-summary.md').write_text('\n'.join(text)+'\n')
    print('\n'.join(text))

if __name__ == '__main__':
    main()
