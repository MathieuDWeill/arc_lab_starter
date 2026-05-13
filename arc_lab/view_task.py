from __future__ import annotations
import argparse
from arc_lab.io import load_task
from arc_lab.grid import pretty


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('task')
    ap.add_argument('--limit', type=int, default=3)
    args = ap.parse_args()
    task = load_task(args.task)
    for part in ['train', 'test', 'arc-gen']:
        pairs = task.get(part, [])[:args.limit]
        if not pairs: continue
        print(f'\n=== {part} ===')
        for i, p in enumerate(pairs):
            print(f'\n--- pair {i} input ---')
            print(pretty(p['input']))
            print(f'--- pair {i} output ---')
            print(pretty(p['output']))

if __name__ == '__main__':
    main()
