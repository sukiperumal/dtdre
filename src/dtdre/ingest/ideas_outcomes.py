"""Restricted endpoint availability reader. The returned payload contains no labels."""
from __future__ import annotations

import csv
from collections import Counter, defaultdict
from pathlib import Path
from typing import Callable

OUTCOME_FIELDS = tuple(f'ILAE_Year{i}' for i in range(1, 6))
DOCUMENTED_MISSING_CODES = frozenset({'na'})


def restricted_outcome_availability(path: Path, normalize_id: Callable, id_column: str = 'ID'):
    """Reduce endpoint cells immediately to recorded, documented missing or unknown.

    Duplicate rows are reconciled only at availability level. The original classes
    are never compared or returned. Disagreeing availability is unresolved.
    """
    observations = defaultdict(lambda: defaultdict(set))
    row_count = 0
    with path.open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.reader(stream)
        header = next(reader, [])
        if id_column not in header:
            raise ValueError('Clinical metadata lacks the documented ID column')
        id_index = header.index(id_column)
        indices = {field: header.index(field) for field in OUTCOME_FIELDS if field in header}
        for row in reader:
            pid = normalize_id(row[id_index] if id_index < len(row) else None)
            if pid is None:
                continue
            row_count += 1
            for field in OUTCOME_FIELDS:
                index = indices.get(field)
                if index is None:
                    state = 'field_absent'
                elif index >= len(row) or not row[index].strip():
                    state = 'undocumented_blank'
                elif row[index].strip().casefold() in DOCUMENTED_MISSING_CODES:
                    state = 'documented_missing'
                else:
                    state = 'recorded'
                observations[pid][field].add(state)
    flags, counts = {}, {field: Counter() for field in OUTCOME_FIELDS}
    for pid, fields in observations.items():
        flags[pid] = {}
        for field, states in fields.items():
            state = next(iter(states)) if len(states) == 1 else 'duplicate_availability_conflict'
            counts[field][state] += 1
            flags[pid][field] = True if state == 'recorded' else False if state == 'documented_missing' else None
    return flags, {
        'rows_with_ids': len(flags), 'duplicate_id_rows': row_count - len(flags),
        'fields': {field: dict(count) for field, count in counts.items()},
        'missing_codes': ['NA'], 'outcome_values_returned_or_logged': False,
        'values_read_for_availability_only': True,
    }
