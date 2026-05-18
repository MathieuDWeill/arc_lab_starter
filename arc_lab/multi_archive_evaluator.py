from __future__ import annotations

import argparse
import csv
import hashlib
import re
import shutil
import tempfile
import zipfile
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import onnx

from arc_lab.kaggle_strict_validate import strict_validate_zip, validate_model
from arc_lab.local_cost_oracle import CostStats, score_path


TASK_RE = re.compile(r'task(\d{3})\.onnx$', re.IGNORECASE)
MAX_BYTES = 1_440_000
PROTECTED_BEST_SHA = 'f067ec09f1f2c6fd6002ee573c0018f06105ada2b1dfa67b14cbf74ad3d0c4b3'


@dataclass(frozen=True)
class Source:
    label: str
    kind: str
    path: Path


@dataclass
class Candidate:
    task_id: str
    source: Source
    path: Path
    original_name: str
    sha256: str
    readable: bool
    read_error: str
    node_count: int
    ops: str
    stats: CostStats | None
    strict_ok: bool
    strict_reasons: str


def _clean(value: object) -> str:
    return str(value).replace('\n', '\\n').replace('\r', '\\r')


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def _source_label(path: Path) -> str:
    stem = re.sub(r'[^A-Za-z0-9_.-]+', '_', path.stem).strip('_')
    return stem or 'source'


def _task_id_from_name(name: str) -> str | None:
    match = TASK_RE.search(Path(name).name)
    if not match:
        return None
    idx = int(match.group(1))
    if idx == 0:
        return None
    if 1 <= idx <= 400:
        return f'task{idx:03d}'
    return None


def _read_model_info(path: Path) -> tuple[bool, str, int, str]:
    try:
        model = onnx.load(path)
        onnx.checker.check_model(model)
        return True, '', len(model.graph.node), '+'.join(sorted({node.op_type for node in model.graph.node}))
    except Exception as exc:
        return False, _clean(f'{type(exc).__name__}:{exc}'), 0, ''


def _zip_task_entries(zip_path: Path) -> dict[str, str]:
    entries: dict[str, str] = {}
    with zipfile.ZipFile(zip_path) as z:
        for info in sorted(z.infolist(), key=lambda item: item.filename):
            if info.is_dir():
                continue
            task_id = _task_id_from_name(info.filename)
            if task_id is None:
                continue
            entries.setdefault(task_id, info.filename)
    return entries


def _extract_zip_source(zip_path: Path, out_dir: Path) -> tuple[Source, dict[str, tuple[Path, str]]]:
    label = _source_label(zip_path)
    src = Source(label=label, kind='zip', path=zip_path)
    out_dir.mkdir(parents=True, exist_ok=True)
    entries = _zip_task_entries(zip_path)
    result: dict[str, tuple[Path, str]] = {}
    with zipfile.ZipFile(zip_path) as z:
        for task_id, original in sorted(entries.items()):
            out_path = out_dir / f'{task_id}.onnx'
            with z.open(original) as inp, out_path.open('wb') as out:
                shutil.copyfileobj(inp, out)
            result[task_id] = (out_path, original)
    return src, result


def _directory_task_entries(directory: Path) -> dict[str, tuple[Path, str]]:
    result: dict[str, tuple[Path, str]] = {}
    for path in sorted(directory.rglob('task*.onnx')):
        task_id = _task_id_from_name(path.name)
        if task_id is None:
            continue
        result.setdefault(task_id, (path, str(path.relative_to(directory))))
    return result


def _discover_sources(args: argparse.Namespace) -> list[Source]:
    sources: list[Source] = []
    seen: set[Path] = set()
    for item in args.archives:
        path = Path(item).expanduser()
        if path.exists() and path.resolve() not in seen:
            seen.add(path.resolve())
            sources.append(Source(_source_label(path), 'zip', path))
    if args.downloads_glob:
        for path in sorted(Path('/Users/mathieu/Downloads').glob(args.downloads_glob)):
            if path.suffix.lower() == '.zip' and path.resolve() not in seen:
                seen.add(path.resolve())
                sources.append(Source(_source_label(path), 'zip', path))
    if args.include_existing:
        root = Path(args.public_sources_dir)
        for directory in sorted(root.glob('archive*')):
            if directory.is_dir() and directory.resolve() not in seen:
                seen.add(directory.resolve())
                sources.append(Source(directory.name, 'directory', directory))
    return sources


def _baseline_map(best_zip: Path, out_dir: Path) -> dict[str, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}
    with zipfile.ZipFile(best_zip) as z:
        for info in z.infolist():
            if info.is_dir():
                continue
            task_id = _task_id_from_name(info.filename)
            if task_id is None:
                continue
            out_path = out_dir / f'{task_id}.onnx'
            with z.open(info) as inp, out_path.open('wb') as out:
                shutil.copyfileobj(inp, out)
            paths[task_id] = out_path
    return paths


def _score_and_validate(
    path: Path,
    task_id: str,
    data_dir: Path,
    score_cache: dict[tuple[str, str], CostStats],
    strict_cache: dict[tuple[str, str], tuple[bool, str]],
) -> tuple[CostStats, bool, str]:
    digest = _sha256(path)
    key = (digest, task_id)
    task_path = data_dir / f'{task_id}.json'
    if key not in score_cache:
        score_cache[key] = score_path(path, task_path if task_path.exists() else None, run_profile=True)
    if key not in strict_cache:
        if task_path.exists():
            result = validate_model(path, task_path, max_opset=20, max_ir=10)
            strict_cache[key] = (result.ok, _clean(';'.join(result.reasons[:12])))
        else:
            strict_cache[key] = (False, 'missing_task_json')
    strict_ok, strict_reasons = strict_cache[key]
    return score_cache[key], strict_ok, strict_reasons


def _write_csv(path: Path, rows: list[dict], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows([{key: row.get(key, '') for key in fieldnames} for row in rows])


def _write_zip(files: dict[str, Path], out_zip: Path) -> None:
    out_zip.parent.mkdir(parents=True, exist_ok=True)
    if out_zip.exists():
        out_zip.unlink()
    with zipfile.ZipFile(out_zip, 'w', compression=zipfile.ZIP_DEFLATED) as z:
        for name, path in sorted(files.items()):
            z.write(path, name)


def evaluate(args: argparse.Namespace) -> dict:
    best_zip = Path(args.best_zip)
    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    exp_dir = Path(args.experiments_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    exp_dir.mkdir(parents=True, exist_ok=True)

    best_sha = _sha256(best_zip)
    if best_sha != PROTECTED_BEST_SHA and not args.allow_best_sha_mismatch:
        raise SystemExit(f'protected best SHA mismatch: {best_sha}')

    sources = _discover_sources(args)
    if not sources:
        raise SystemExit('no sources found')

    inventory_rows: list[dict] = []
    comparison_rows: list[dict] = []
    rejected_rows: list[dict] = []
    replacement_rows: list[dict] = []
    source_counts: dict[str, Counter] = defaultdict(Counter)
    candidates_by_task: dict[str, list[Candidate]] = defaultdict(list)
    score_cache: dict[tuple[str, str], CostStats] = {}
    strict_cache: dict[tuple[str, str], tuple[bool, str]] = {}

    with tempfile.TemporaryDirectory(prefix='multi_archive_eval_') as td:
        tmp = Path(td)
        baseline = _baseline_map(best_zip, tmp / 'baseline')
        baseline_stats: dict[str, CostStats] = {}
        for task_id, path in sorted(baseline.items()):
            stats, _, _ = _score_and_validate(path, task_id, data_dir, score_cache, strict_cache)
            baseline_stats[task_id] = stats

        for source in sources:
            if source.kind == 'zip':
                src, entries = _extract_zip_source(source.path, tmp / 'sources' / source.label)
                source = src
            else:
                entries = _directory_task_entries(source.path)
            source_counts[source.label]['present'] = len(entries)
            for task_id, (path, original_name) in sorted(entries.items()):
                readable, read_error, nodes, ops = _read_model_info(path)
                digest = _sha256(path)
                stats = None
                strict_ok = False
                strict_reasons = ''
                if readable:
                    stats, strict_ok, strict_reasons = _score_and_validate(path, task_id, data_dir, score_cache, strict_cache)
                else:
                    source_counts[source.label]['read_errors'] += 1
                exact_ok = stats.valid is True if stats is not None else False
                if exact_ok:
                    source_counts[source.label]['exact_ok'] += 1
                else:
                    source_counts[source.label]['exact_fail'] += 1
                if strict_ok:
                    source_counts[source.label]['strict_ok'] += 1
                else:
                    source_counts[source.label]['strict_fail'] += 1
                candidate = Candidate(
                    task_id=task_id,
                    source=source,
                    path=path,
                    original_name=original_name,
                    sha256=digest,
                    readable=readable,
                    read_error=read_error,
                    node_count=nodes,
                    ops=ops,
                    stats=stats,
                    strict_ok=strict_ok,
                    strict_reasons=strict_reasons,
                )
                candidates_by_task[task_id].append(candidate)
                inventory_rows.append({
                    'source': source.label,
                    'source_kind': source.kind,
                    'source_path': str(source.path),
                    'task_id': task_id,
                    'original_name': original_name,
                    'path': str(path),
                    'sha256': digest,
                    'size_bytes': path.stat().st_size,
                    'readable': str(readable).lower(),
                    'read_error': read_error,
                    'node_count': nodes,
                    'ops': ops,
                    'exact_valid': str(exact_ok).lower(),
                    'exact_reason': _clean(stats.reason if stats else ''),
                    'strict_ok': str(strict_ok).lower(),
                    'strict_reasons': strict_reasons,
                })

        selected: dict[str, Candidate] = {}
        for task_idx in range(1, 401):
            task_id = f'task{task_idx:03d}'
            base = baseline_stats[task_id]
            best: Candidate | None = None
            for cand in candidates_by_task.get(task_id, []):
                stats = cand.stats
                delta = (stats.estimated_score - base.estimated_score) if stats else -base.estimated_score
                valid_for_selection = bool(stats and stats.valid is True and cand.strict_ok)
                decision = 'accepted_candidate' if valid_for_selection and delta > 0 else 'rejected'
                reasons = []
                if not cand.readable:
                    reasons.append(f'not_readable:{cand.read_error}')
                if stats and stats.valid is not True:
                    reasons.append(f'not_exact:{_clean(stats.reason)}')
                if not cand.strict_ok:
                    reasons.append(f'strict_failed:{cand.strict_reasons}')
                if delta <= 0:
                    reasons.append(f'not_higher_score:{delta:.6f}')
                row = {
                    'task_id': task_id,
                    'source': cand.source.label,
                    'source_kind': cand.source.kind,
                    'source_path': str(cand.source.path),
                    'candidate_path': str(cand.path),
                    'original_name': cand.original_name,
                    'candidate_sha256': cand.sha256,
                    'baseline_score': f'{base.estimated_score:.6f}',
                    'candidate_score': f'{stats.estimated_score:.6f}' if stats else '',
                    'score_delta': f'{delta:.6f}',
                    'baseline_cost': base.cost,
                    'candidate_cost': stats.cost if stats else '',
                    'baseline_params': base.params,
                    'candidate_params': stats.params if stats else '',
                    'baseline_memory': base.memory,
                    'candidate_memory': stats.memory if stats else '',
                    'baseline_size': base.size_bytes,
                    'candidate_size': cand.path.stat().st_size,
                    'baseline_ops': base.ops,
                    'candidate_ops': cand.ops,
                    'readable': str(cand.readable).lower(),
                    'exact_valid': str(bool(stats and stats.valid is True)).lower(),
                    'strict_ok': str(cand.strict_ok).lower(),
                    'decision': decision,
                    'reason': 'ok' if decision == 'accepted_candidate' else '; '.join(reasons),
                }
                comparison_rows.append(row)
                if decision != 'accepted_candidate':
                    rejected_rows.append(row)
                elif best is None or stats.estimated_score > best.stats.estimated_score:  # type: ignore[union-attr]
                    best = cand
            if best is not None:
                selected[task_id] = best

        candidate_files = {f'{task_id}.onnx': path for task_id, path in baseline.items()}
        total_delta = 0.0
        for task_id, cand in sorted(selected.items()):
            base = baseline_stats[task_id]
            delta = cand.stats.estimated_score - base.estimated_score  # type: ignore[union-attr]
            if delta <= 0:
                continue
            candidate_files[f'{task_id}.onnx'] = cand.path
            total_delta += delta
            source_counts[cand.source.label]['selected'] += 1
            replacement_rows.append({
                'task_id': task_id,
                'source': cand.source.label,
                'source_kind': cand.source.kind,
                'source_path': str(cand.source.path),
                'candidate_path': str(cand.path),
                'original_name': cand.original_name,
                'candidate_sha256': cand.sha256,
                'baseline_score': f'{base.estimated_score:.6f}',
                'candidate_score': f'{cand.stats.estimated_score:.6f}',  # type: ignore[union-attr]
                'score_delta': f'{delta:.6f}',
                'baseline_cost': base.cost,
                'candidate_cost': cand.stats.cost,  # type: ignore[union-attr]
                'baseline_params': base.params,
                'candidate_params': cand.stats.params,  # type: ignore[union-attr]
                'baseline_memory': base.memory,
                'candidate_memory': cand.stats.memory,  # type: ignore[union-attr]
                'baseline_size': base.size_bytes,
                'candidate_size': cand.path.stat().st_size,
                'baseline_ops': base.ops,
                'candidate_ops': cand.ops,
            })

        inv_fields = [
            'source', 'source_kind', 'source_path', 'task_id', 'original_name', 'path', 'sha256',
            'size_bytes', 'readable', 'read_error', 'node_count', 'ops', 'exact_valid',
            'exact_reason', 'strict_ok', 'strict_reasons',
        ]
        comp_fields = [
            'task_id', 'source', 'source_kind', 'source_path', 'candidate_path', 'original_name',
            'candidate_sha256', 'baseline_score', 'candidate_score', 'score_delta', 'baseline_cost',
            'candidate_cost', 'baseline_params', 'candidate_params', 'baseline_memory',
            'candidate_memory', 'baseline_size', 'candidate_size', 'baseline_ops', 'candidate_ops',
            'readable', 'exact_valid', 'strict_ok', 'decision', 'reason',
        ]
        repl_fields = [
            'task_id', 'source', 'source_kind', 'source_path', 'candidate_path', 'original_name',
            'candidate_sha256', 'baseline_score', 'candidate_score', 'score_delta', 'baseline_cost',
            'candidate_cost', 'baseline_params', 'candidate_params', 'baseline_memory',
            'candidate_memory', 'baseline_size', 'candidate_size', 'baseline_ops', 'candidate_ops',
        ]
        _write_csv(out_dir / 'multi_archive_inventory.csv', inventory_rows, inv_fields)
        _write_csv(out_dir / 'multi_archive_comparison.csv', comparison_rows, comp_fields)
        _write_csv(out_dir / 'multi_archive_replacements.csv', replacement_rows, repl_fields)
        _write_csv(out_dir / 'multi_archive_rejected.csv', rejected_rows, comp_fields)

        blend_zip = exp_dir / 'multi_archive_candidate_blend.zip'
        fixed_zip = exp_dir / 'multi_archive_candidate_blend_strict_fixed.zip'
        strict_report = out_dir / 'multi_archive_candidate_blend_strict_report.csv'
        blend_sha = ''
        fixed_sha = ''
        full_strict_passed = False
        if total_delta > 0 and replacement_rows:
            _write_zip(candidate_files, blend_zip)
            blend_sha = _sha256(blend_zip)
            strict_result = strict_validate_zip(
                blend_zip,
                data_dir,
                fixed_zip,
                strict_report,
                fallback_zip=best_zip,
                max_opset=20,
                max_ir=10,
            )
            fixed_sha = _sha256(fixed_zip) if fixed_zip.exists() else ''
            full_strict_passed = not strict_result['failing'] and not strict_result['removed']
            if not full_strict_passed:
                blend_zip.unlink(missing_ok=True)
        else:
            blend_zip.unlink(missing_ok=True)
            fixed_zip.unlink(missing_ok=True)

    top_gains = sorted(replacement_rows, key=lambda row: float(row['score_delta']), reverse=True)[:50]
    summary_lines = [
        '# Multi Archive Evaluation',
        '',
        f'Protected best: `{best_zip}`',
        f'Protected best SHA: `{best_sha}`',
        f'Sources evaluated: `{len(sources)}`',
        '',
        '## Source Counts',
        '',
        '| source | present | exact_ok | exact_fail | strict_ok | strict_fail | selected |',
        '|---|---:|---:|---:|---:|---:|---:|',
    ]
    for source in sources:
        counts = source_counts[source.label]
        summary_lines.append(
            f'| {source.label} | {counts["present"]} | {counts["exact_ok"]} | {counts["exact_fail"]} | '
            f'{counts["strict_ok"]} | {counts["strict_fail"]} | {counts["selected"]} |'
        )
    summary_lines.extend([
        '',
        '## Selected Replacements',
        '',
        f'Total estimated score delta: `{total_delta:.6f}`',
        f'Candidate blend created: `{str(blend_zip) if blend_sha else ""}`',
        f'Candidate blend SHA256: `{blend_sha}`',
        f'Strict fixed output: `{str(fixed_zip) if fixed_sha else ""}`',
        f'Strict fixed SHA256: `{fixed_sha}`',
        f'Full 400-ONNX strict validation passed: `{str(full_strict_passed).lower()}`',
        '',
        '| task | source | delta | baseline cost | candidate cost |',
        '|---|---|---:|---:|---:|',
    ])
    for row in top_gains:
        summary_lines.append(
            f'| {row["task_id"]} | {row["source"]} | {row["score_delta"]} | '
            f'{row["baseline_cost"]} | {row["candidate_cost"]} |'
        )
    (out_dir / 'multi_archive_summary.md').write_text('\n'.join(summary_lines) + '\n')

    return {
        'sources': sources,
        'source_counts': source_counts,
        'replacements': replacement_rows,
        'total_delta': total_delta,
        'blend_zip': str(blend_zip) if blend_sha else '',
        'blend_sha': blend_sha,
        'fixed_zip': str(fixed_zip) if fixed_sha else '',
        'fixed_sha': fixed_sha,
        'full_strict_passed': full_strict_passed,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description='Evaluate public ONNX archives against the protected best submission.')
    ap.add_argument('archives', nargs='*', help='Archive zip paths to evaluate.')
    ap.add_argument('--downloads-glob', default='archive*.zip', help='Additional /Users/mathieu/Downloads glob to include, or empty to disable.')
    ap.add_argument('--include-existing', action='store_true', default=True, help='Include submissions/public_sources/archive*/ directories.')
    ap.add_argument('--no-include-existing', action='store_false', dest='include_existing')
    ap.add_argument('--public-sources-dir', default='submissions/public_sources')
    ap.add_argument('--best-zip', default='submissions/best_5743_35_submission.zip')
    ap.add_argument('--data-dir', default='data')
    ap.add_argument('--out-dir', default='submissions')
    ap.add_argument('--experiments-dir', default='submissions/experiments')
    ap.add_argument('--allow-best-sha-mismatch', action='store_true')
    args = ap.parse_args()
    result = evaluate(args)
    print(f'sources_evaluated={len(result["sources"])}')
    for source in result['sources']:
        counts = result['source_counts'][source.label]
        print(
            f'{source.label}: present={counts["present"]} exact_ok={counts["exact_ok"]} '
            f'exact_fail={counts["exact_fail"]} strict_ok={counts["strict_ok"]} '
            f'strict_fail={counts["strict_fail"]} selected={counts["selected"]}'
        )
    print(f'replacements={len(result["replacements"])}')
    print(f'total_estimated_score_delta={result["total_delta"]:.6f}')
    for row in sorted(result['replacements'], key=lambda r: float(r['score_delta']), reverse=True)[:50]:
        print(
            f'REPLACE {row["task_id"]} source={row["source"]} delta={row["score_delta"]} '
            f'cost={row["baseline_cost"]}->{row["candidate_cost"]}'
        )
    print(f'candidate_zip={result["blend_zip"]}')
    print(f'candidate_zip_sha256={result["blend_sha"]}')
    print(f'strict_fixed_zip={result["fixed_zip"]}')
    print(f'strict_fixed_zip_sha256={result["fixed_sha"]}')
    print(f'full_strict_passed={str(result["full_strict_passed"]).lower()}')


if __name__ == '__main__':
    main()
