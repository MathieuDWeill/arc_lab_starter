from __future__ import annotations
import argparse, csv
from collections import Counter
from pathlib import Path
from arc_lab.diagnostics import nearest_failed_rule, select_candidates
from arc_lab.io import load_task, list_task_files
from arc_lab.rules import FINDERS


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('data_dir')
    ap.add_argument('--max-tasks', type=int, default=400)
    ap.add_argument('--report', default='')
    args = ap.parse_args()
    counts = Counter()
    rows = []
    for path in list_task_files(args.data_dir)[:args.max_tasks]:
        task = load_task(path)
        found, diagnostic = select_candidates(task, FINDERS)
        near_rule, near_idx = nearest_failed_rule(task)
        if found:
            counts[found.name] += 1
            rows.append({
                'task': path.stem,
                'rule': found.name,
                'export_kind': found.export_kind,
                'status': 'ok',
                'reason': found.reason,
                'diagnostic_rule': diagnostic.name if diagnostic else '',
                'why_not_exported': '',
                'nearest_failed_rule': near_rule,
                'first_failing_pair_index': near_idx,
            })
            print(f'OK  {path.name}: {found.name} [{found.export_kind}]')
        elif diagnostic:
            counts[f'diagnostic:{diagnostic.name}'] += 1
            rows.append({
                'task': path.stem,
                'rule': '',
                'export_kind': '',
                'status': 'diagnostic',
                'reason': diagnostic.reason,
                'diagnostic_rule': diagnostic.name,
                'why_not_exported': f'no safe exporter for export_kind={diagnostic.export_kind}',
                'nearest_failed_rule': near_rule,
                'first_failing_pair_index': near_idx,
            })
            print(f'??  {path.name}: {diagnostic.name} [{diagnostic.export_kind}]')
        else:
            counts['unsolved'] += 1
            rows.append({
                'task': path.stem,
                'rule': '',
                'export_kind': '',
                'status': 'unsolved',
                'reason': 'no rule matched train+test+arc-gen',
                'diagnostic_rule': '',
                'why_not_exported': '',
                'nearest_failed_rule': near_rule,
                'first_failing_pair_index': near_idx,
            })
            print(f'--  {path.name}: unsolved')
    print('\n=== résumé ===')
    for k, v in counts.most_common():
        print(f'{k}: {v}')
    if args.report:
        report_path = Path(args.report)
        report_path.parent.mkdir(parents=True, exist_ok=True)
        with report_path.open('w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=[
                'task', 'rule', 'export_kind', 'status', 'reason',
                'diagnostic_rule', 'why_not_exported', 'nearest_failed_rule',
                'first_failing_pair_index',
            ])
            writer.writeheader()
            writer.writerows(rows)
        print(f'\nRapport: {report_path}')

if __name__ == '__main__':
    main()
