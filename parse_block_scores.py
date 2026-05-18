from __future__ import annotations

import argparse
import csv
import re
import subprocess
import sys
from pathlib import Path


ANDREY_BLOCK_SCORES = {
    '00': 585.40,
    '01': 577.08,
    '02': 601.81,
    '03': 588.19,
    '04': 583.29,
    '05': 549.21,
    '06': 586.51,
    '07': 593.39,
    '08': 623.73,
    '09': 555.07,
}


def task_range(block: str) -> str:
    start = int(block) * 40 + 1
    end = start + 39
    return f'task{start:03d}-task{end:03d}'


def fetch_submissions(competition: str) -> str:
    result = subprocess.run(
        ['kaggle', 'competitions', 'submissions', competition],
        text=True,
        capture_output=True,
        check=True,
    )
    return result.stdout


def parse_scores(text: str) -> dict[str, float]:
    scores: dict[str, float] = {}
    pattern = re.compile(r'block ablation\s+(\d{2})', re.IGNORECASE)
    for line in text.splitlines():
        match = pattern.search(line)
        if not match:
            continue
        numbers = re.findall(r'-?\d+(?:\.\d+)?', line)
        if not numbers:
            continue
        # Kaggle CLI rows end with public/private scores when scored. The last
        # decimal-looking number is the public score in normal CLI output.
        score = None
        for token in reversed(numbers):
            if '.' in token:
                score = float(token)
                break
        if score is None:
            continue
        scores[match.group(1)] = score
    return scores


def write_reports(scores: dict[str, float], baseline_score: float, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for block in sorted(ANDREY_BLOCK_SCORES):
        ablated = scores.get(block)
        drop = baseline_score - ablated if ablated is not None else None
        rows.append({
            'block': block,
            'task_range': task_range(block),
            'ablated_score': '' if ablated is None else f'{ablated:.6f}',
            'score_drop': '' if drop is None else f'{drop:.6f}',
            'priority_rank': '',
            'andrey_block_score': f'{ANDREY_BLOCK_SCORES[block]:.2f}',
            'estimated_gap_vs_andrey': '' if drop is None else f'{drop - ANDREY_BLOCK_SCORES[block]:.6f}',
        })
    ranked = sorted(
        [row for row in rows if row['score_drop']],
        key=lambda row: float(row['score_drop']),
        reverse=True,
    )
    rank_by_block = {row['block']: str(idx + 1) for idx, row in enumerate(ranked)}
    for row in rows:
        row['priority_rank'] = rank_by_block.get(row['block'], '')

    csv_path = out_dir / 'block_scores.csv'
    with csv_path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    md_path = out_dir / 'block_scores.md'
    lines = [
        '# Block Ablation Scores',
        '',
        f'Baseline score: `{baseline_score:.6f}`',
        '',
        '| block | task range | ablated score | score drop | rank | Andrey block | gap vs Andrey |',
        '|---|---|---:|---:|---:|---:|---:|',
    ]
    for row in rows:
        lines.append(
            f"| {row['block']} | {row['task_range']} | {row['ablated_score']} | "
            f"{row['score_drop']} | {row['priority_rank']} | {row['andrey_block_score']} | "
            f"{row['estimated_gap_vs_andrey']} |"
        )
    md_path.write_text('\n'.join(lines) + '\n')


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--baseline-score', type=float, default=5743.35)
    parser.add_argument('--competition', default='neurogolf-2026')
    parser.add_argument('--input', default='', help='Optional saved Kaggle submissions text')
    parser.add_argument('--out-dir', default='submissions/block_ablation')
    args = parser.parse_args()

    if args.input:
        text = Path(args.input).read_text()
    else:
        try:
            text = fetch_submissions(args.competition)
        except Exception as exc:
            print(f'failed to fetch Kaggle submissions: {type(exc).__name__}: {exc}', file=sys.stderr)
            raise
    scores = parse_scores(text)
    write_reports(scores, args.baseline_score, Path(args.out_dir))
    print(f'Parsed block scores: {len(scores)}/10')
    print(f'CSV: {Path(args.out_dir) / "block_scores.csv"}')
    print(f'Markdown: {Path(args.out_dir) / "block_scores.md"}')


if __name__ == '__main__':
    main()
