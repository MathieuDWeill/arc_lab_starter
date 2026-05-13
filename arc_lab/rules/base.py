from __future__ import annotations
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional
from arc_lab.io import Task, iter_pairs, Grid

@dataclass
class RuleResult:
    name: str
    params: Dict[str, Any]
    predict: Callable[[Grid], Grid]
    export_kind: str
    reason: str = ''


def validate_rule(task: Task, result: RuleResult, parts=('train','test','arc-gen')) -> bool:
    for pair in iter_pairs(task, parts):
        if result.predict(pair['input']) != pair['output']:
            return False
    return True
