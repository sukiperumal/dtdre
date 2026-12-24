"""Independent, local-source check of the lexical structural candidate cohorts.

This deliberately re-reads the ROI/resection sources and primary matrices instead
of relying on the audit's participant manifest or QC rows. Endpoint availability
flags are supplied by the restricted utility; this module never reads classes.
"""
from __future__ import annotations

import csv
from collections import Counter, defaultdict
import re
from pathlib import Path

import numpy as np
from openpyxl import load_workbook


def _id(value):
    text = re.sub(r'^sub[-_]', '', str(value).strip().strip('"\'').casefold())
    if re.fullmatch(r'\d+(?:\.0+)?', text):
        return str(int(text.split('.')[0]))
    return text


def _roi(value):
    value = str(value).strip().strip('"\'').lower()
    if value.startswith('l.'):
        return 'ctx-lh-' + value[2:]
    if value.startswith('r.'):
        return 'ctx-rh-' + value[2:]
    return value


def check_candidate_cohorts(metadata_path: Path | None, labels_path: Path | None,
                            resection_path: Path | None, network_root: Path, mask_root: Path,
                            endpoint_flags: dict, *, ambiguous: bool = False):
    if ambiguous:
        return {'status': 'PENDING', 'reason': 'Source-level identity conflicts require manual reconciliation'}
    patients = set()
    if metadata_path:
        with metadata_path.open(encoding='utf-8-sig', newline='') as stream:
            reader = csv.reader(stream)
            id_idx = next(reader).index('ID')
            patients = {_id(row[id_idx]) for row in reader if len(row) > id_idx and row[id_idx].strip()}
    complete, region_names = set(), []
    if resection_path:
        with resection_path.open(encoding='utf-8-sig', newline='') as stream:
            reader = csv.reader(stream)
            headings = next(reader)
            matrix = list(reader)
        region_names = [_roi(row[0]) for row in matrix if row]
        ids = [_id(x) for x in headings[1:]]
        duplicates = Counter(ids)
        for index, pid in enumerate(ids, 1):
            if duplicates[pid] != 1 or not matrix:
                continue
            try:
                values = np.array([float(row[index]) for row in matrix])
            except (IndexError, ValueError):
                continue
            if len(values) == 82 and np.isfinite(values).all() and (values >= 0).all() and (values <= 1).all() and (values > 0).any():
                complete.add(pid)
    labels = []
    if labels_path:
        workbook = load_workbook(labels_path, read_only=True, data_only=True)
        try:
            if 'scale36' in workbook.sheetnames:
                labels = [_roi(row[0]) for row in workbook['scale36'].iter_rows(values_only=True) if row and row[0] is not None]
        finally:
            workbook.close()
    lexical = len(labels) == len(region_names) == len(set(labels)) == len(set(region_names)) == 82 and set(labels) == set(region_names)
    primary = defaultdict(list)
    for path in network_root.rglob('*_CountScaled.csv'):
        parts = path.relative_to(network_root).parts
        if parts[0] != 'probabilistic_tractography' or 'Lausanne-36' not in parts:
            continue
        match = re.match(r'sub[-_](.+?)_ses-\d+_', path.name, re.I)
        if not match:
            continue
        primary[_id(match.group(1))].append(path)
    numerically_valid = set()
    for pid, files in primary.items():
        if len(files) != 1:
            continue
        try:
            matrix = np.loadtxt(files[0], delimiter=',', comments=None, ndmin=2)
        except (OSError, ValueError):
            continue
        if (matrix.shape == (82, 82) and np.isfinite(matrix).all() and (matrix >= 0).all()
                and np.array_equal(matrix, matrix.T) and not np.diag(matrix).any() and matrix.any()):
            numerically_valid.add(pid)
    followup = {_id(pid) for pid, flags in endpoint_flags.items() if flags.get('ILAE_Year1') is True}
    mask_ids = set()
    for path in mask_root.rglob('*.nii.gz'):
        match = re.search(r'(?:^|/)sub[-_]([^/]+)/ses-\d+/',path.relative_to(mask_root).as_posix(),re.I)
        if match:
            mask_ids.add(_id(match.group(1)))
    a = patients & numerically_valid & complete & followup if lexical else set()
    b = a & mask_ids
    return {'status': 'PASS', 'method': 'Independent source CSV/workbook/primary matrix and mask path checks; restricted follow-up Booleans',
            'primary_matrix_files': sum(len(v) for v in primary.values()),
            'primary_valid_unique_patients': len(numerically_valid & patients),
            'lexical_one_to_one_match': lexical, 'same_order_count': sum(a == b for a,b in zip(labels,region_names)),
            'counts': {'A_candidate_structural_resection_year1': len(a), 'B_plus_matched_mask': len(b)}}
