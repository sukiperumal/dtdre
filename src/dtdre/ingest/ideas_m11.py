"""Outcome-blinded IDEAS I/II M1.1 inventory, eligibility, and QC audit.

The audit writes all participant-level artifacts only under the caller-provided external
output directory. No clinical outcome values are returned; the restricted helper below emits
only documented-missingness flags for endpoint availability.
"""

from __future__ import annotations

import csv
import gzip
import hashlib
import io
import json
import math
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import struct
import tempfile
import time
import resource
import platform
import subprocess
import zlib
from concurrent.futures import ProcessPoolExecutor
from collections import Counter, defaultdict
from datetime import datetime, timezone
from typing import Any, Iterable
from zipfile import ZipFile

import numpy as np


from dtdre.ingest.ideas_outcomes import (
    DOCUMENTED_MISSING_CODES, OUTCOME_FIELDS,
    restricted_outcome_availability as _restricted_outcome_availability,
)

PRIMARY_FAMILY = "probabilistic_tractography"
PRIMARY_ATLAS = "Lausanne-36"
PRIMARY_MEASURE = "CountScaled"
ATLAS_DIMS = {"scale36": 82, "scale60": 128, "scale125": 233, "scale250": 462}
CROSSWALK_VERSION = "ideas-dk-lausanne-v1"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _atomic_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False) as stream:
        temp = Path(stream.name)
        json.dump(payload, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    temp.replace(path)


def _write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if fieldnames is None:
        fieldnames = list(dict.fromkeys(key for row in rows for key in row)) if rows else []
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", newline="", dir=path.parent, delete=False) as stream:
        temp = Path(stream.name)
        writer = csv.DictWriter(stream, fieldnames=fieldnames, extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
        stream.flush()
        os.fsync(stream.fileno())
    temp.replace(path)


def _is_metadata_member(path: PurePosixPath) -> bool:
    return any(part == "__MACOSX" for part in path.parts) or path.name.startswith("._") or path.name == ".DS_Store"


def safe_extract_zip(archive: Path, destination: Path, *, max_uncompressed_bytes: int) -> dict[str, int]:
    """Extract a ZIP without traversal, symlinks, duplicate targets, or metadata noise."""
    destination.mkdir(parents=True, exist_ok=True)
    root = destination.resolve()
    with ZipFile(archive) as source:
        infos = source.infolist()
        declared = sum(item.file_size for item in infos if not item.is_dir() and not _is_metadata_member(PurePosixPath(item.filename)))
        if declared > max_uncompressed_bytes:
            raise ValueError(f"Declared extraction exceeds configured cap: {declared} bytes")
        extracted_files = extracted_bytes = skipped_metadata = 0
        seen: set[str] = set()
        for item in infos:
            normalized = item.filename.replace("\\", "/")
            member = PurePosixPath(normalized)
            if not normalized or normalized.startswith("/") or "\x00" in normalized or any(part in ("", "..") for part in member.parts):
                raise ValueError("ZIP contains an unsafe path")
            mode = (item.external_attr >> 16) & 0o170000
            if mode == 0o120000:
                raise ValueError("ZIP contains a symbolic link; extraction refused")
            if _is_metadata_member(member):
                skipped_metadata += 1
                continue
            target = (destination.joinpath(*member.parts)).resolve()
            if target != root and root not in target.parents:
                raise ValueError("ZIP path escaped extraction root")
            rel = target.relative_to(root).as_posix()
            if rel in seen:
                raise ValueError("ZIP contains duplicate normalized output paths")
            seen.add(rel)
            if item.is_dir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            if target.exists():
                raise FileExistsError(f"Refusing to overwrite an existing extracted file: {target.name}")
            temp = target.with_name(target.name + ".partial")
            with source.open(item, "r") as src, temp.open("xb") as dst:
                shutil.copyfileobj(src, dst, 1024 * 1024)
            if temp.stat().st_size != item.file_size:
                temp.unlink(missing_ok=True)
                raise OSError("Extracted member size did not match ZIP directory")
            temp.replace(target)
            extracted_files += 1
            extracted_bytes += item.file_size
    return {
        "file_count": extracted_files,
        "uncompressed_bytes": extracted_bytes,
        "skipped_metadata_entries": skipped_metadata,
        "declared_uncompressed_bytes": declared,
    }


def canonical_participant_id(value: Any) -> str | None:
    """Conservatively remove a BIDS subject prefix; preserve numeric leading zeros."""
    if value is None:
        return None
    text = str(value).strip().strip("'\" ")
    text = re.sub(r"(?i)^sub[-_]", "", text)
    if not text or text.casefold() in {"na", "nan", "none", "null"}:
        return None
    if re.fullmatch(r"\d+\.0+", text):
        text = text.split(".", 1)[0]
    return text.casefold()


def _read_csv(path: Path, *, excluded_columns: Iterable[str] = ()) -> tuple[list[str], list[dict[str, str]]]:
    excluded = set(excluded_columns)
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream)
        fieldnames = next(reader, None)
        if fieldnames is None:
            raise ValueError(f"CSV has no header: {path.name}")
        headers = [str(name).strip() for name in fieldnames]
        selected = [(index, name) for index, name in enumerate(headers) if name not in excluded]
        rows = []
        for raw in reader:
            rows.append({name: raw[index] if index < len(raw) else "" for index, name in selected})
    return headers, rows


def restricted_outcome_availability(path: Path, id_column: str = "ID"):
    return _restricted_outcome_availability(path, canonical_participant_id, id_column)


def _nifti_header(path: Path, inspect_voxels: bool = True) -> dict[str, Any]:
    """Read NIfTI-1/2 spatial metadata and count nonzero voxels without retaining image data."""
    with gzip.open(path, "rb") as stream:
        header = stream.read(540)
    if len(header) < 348:
        raise ValueError("compressed file is too short for a NIfTI header")
    little = struct.unpack_from("<i", header, 0)[0]
    big = struct.unpack_from(">i", header, 0)[0]
    if little == 348 or big == 348:
        endian = "<" if little == 348 else ">"
        version = 1
        dims = struct.unpack_from(endian + "8h", header, 40)
        ndim = int(dims[0])
        shape = tuple(int(v) for v in dims[1 : ndim + 1])
        datatype = struct.unpack_from(endian + "h", header, 70)[0]
        bitpix = struct.unpack_from(endian + "h", header, 72)[0]
        pixdim = struct.unpack_from(endian + "8f", header, 76)
        vox_offset = max(352, int(struct.unpack_from(endian + "f", header, 108)[0]))
        qform_code, sform_code = struct.unpack_from(endian + "2h", header, 252)
        qb, qc, qd = struct.unpack_from(endian + "3f", header, 256)
        qoffset = struct.unpack_from(endian + "3f", header, 268)
        srows = [struct.unpack_from(endian + "4f", header, offset) for offset in (280, 296, 312)]
        sform_affine = [list(row) for row in srows] + [[0.0, 0.0, 0.0, 1.0]] if sform_code > 0 else None
        units = header[123]
    elif little == 540 or big == 540:
        endian = "<" if little == 540 else ">"
        version = 2
        dims = struct.unpack_from(endian + "8q", header, 16)
        ndim = int(dims[0])
        shape = tuple(int(v) for v in dims[1 : ndim + 1])
        datatype, bitpix = struct.unpack_from(endian + "2h", header, 12)
        pixdim = struct.unpack_from(endian + "8d", header, 104)
        vox_offset = max(544, int(struct.unpack_from(endian + "q", header, 168)[0]))
        qform_code, sform_code = struct.unpack_from(endian + "2i", header, 344)
        qb, qc, qd = struct.unpack_from(endian + "3d", header, 352)
        qoffset = struct.unpack_from(endian + "3d", header, 376)
        srows = [struct.unpack_from(endian + "4d", header, offset) for offset in (400, 432, 464)]
        sform_affine = [list(row) for row in srows] + [[0.0, 0.0, 0.0, 1.0]] if sform_code > 0 else None
        units = header[500]
    else:
        raise ValueError("unrecognized NIfTI header version or byte order")
    dtype_by_code = {
        2: "u1", 4: "i2", 8: "i4", 16: "f4", 32: "c8", 64: "f8", 256: "i1",
        512: "u2", 768: "u4", 1024: "i8", 1280: "u8",
    }
    dtype_code = dtype_by_code.get(datatype)
    if dtype_code is None or bitpix <= 0:
        raise ValueError(f"unsupported NIfTI datatype code {datatype}")
    voxels = math.prod(shape) if shape else 0
    expected_payload = voxels * bitpix // 8
    voxel_count_nonzero = None
    if inspect_voxels and voxels:
        dtype = np.dtype(endian + dtype_code)
        nonzero = 0
        with gzip.open(path, "rb") as stream:
            stream.seek(vox_offset)
            remaining = expected_payload
            byte_block = max(dtype.itemsize, (8 * 1024 * 1024 // dtype.itemsize) * dtype.itemsize)
            while remaining:
                chunk = stream.read(min(byte_block, remaining))
                if not chunk:
                    raise ValueError("NIfTI voxel payload is truncated")
                usable = len(chunk) - (len(chunk) % dtype.itemsize)
                values = np.frombuffer(chunk[:usable], dtype=dtype)
                nonzero += int(np.count_nonzero(values))
                remaining -= usable
        voxel_count_nonzero = nonzero
    # Derive a qform too; prefer sform where present, and retain both in the output.
    a, b, c = float(qb), float(qc), float(qd)
    q_squared = a * a + b * b + c * c
    if q_squared > 1.0:
        scale = math.sqrt(q_squared)
        a, b, c, d = a / scale, b / scale, c / scale, 0.0
    else:
        d = math.sqrt(max(0.0, 1.0 - q_squared))
    rotation = [
        [a * a + d * d - c * c - b * b, 2 * (a * b - c * d), 2 * (a * c + b * d)],
        [2 * (a * b + c * d), d * d + b * b - a * a - c * c, 2 * (b * c - a * d)],
        [2 * (a * c - b * d), 2 * (b * c + a * d), d * d + c * c - b * b - a * a],
    ]
    qfac = -1.0 if float(pixdim[0]) < 0 else 1.0
    qform_affine = (
        [[rotation[row][col] * float(pixdim[col + 1]) * (qfac if col == 2 else 1.0) for col in range(3)] + [float(qoffset[row])] for row in range(3)]
        + [[0.0, 0.0, 0.0, 1.0]]
        if qform_code > 0 else None
    )
    affine = sform_affine if sform_affine is not None else qform_affine
    # Orientation is derived from the selected affine; it does not imply T1 registration.
    orientation = None
    if affine is not None:
        axes = "RALS"  # positive x=R, negative x=L; positive y=A, negative y=P; positive z=S, negative z=I
        labels = []
        for column in range(3):
            vector = [affine[row][column] for row in range(3)]
            axis = int(np.argmax(np.abs(vector)))
            labels.append(("R" if vector[axis] >= 0 else "L") if axis == 0 else (("A" if vector[axis] >= 0 else "P") if axis == 1 else ("S" if vector[axis] >= 0 else "I")))
        orientation = "".join(labels)
    return {
        "version": version,
        "shape": shape,
        "ndim": ndim,
        "datatype_code": int(datatype),
        "dtype": dtype_code,
        "bitpix": int(bitpix),
        "vox_offset": vox_offset,
        "voxel_count": voxels,
        "expected_payload_bytes": expected_payload,
        "voxel_nonzero_count": voxel_count_nonzero,
        "pixdim": tuple(float(x) for x in pixdim[1 : min(4, len(pixdim))]),
        "qform_code": int(qform_code),
        "sform_code": int(sform_code),
        "sform_affine": sform_affine,
        "qform_affine": qform_affine,
        "orientation_from_sform": orientation,
        "xyzt_units_code": int(units),
        "affine_available": affine is not None or qform_code > 0,
    }


def _percentiles(values: np.ndarray | list[float], prefix: str) -> dict[str, float | None]:
    array = np.asarray(values, dtype=float)
    if array.size == 0 or not np.isfinite(array).all():
        return {f"{prefix}_p{q}": None for q in (0, 25, 50, 75, 95, 100)}
    quantiles = np.percentile(array, [0, 25, 50, 75, 95, 100])
    return {f"{prefix}_p{q}": float(value) for q, value in zip((0, 25, 50, 75, 95, 100), quantiles, strict=True)}


def _components(matrix: np.ndarray) -> tuple[int, int]:
    """Connected components of the positive off-diagonal undirected support."""
    adjacency = (matrix > 0) | (matrix.T > 0)
    np.fill_diagonal(adjacency, False)
    seen = np.zeros(matrix.shape[0], dtype=bool)
    isolated = int(np.count_nonzero(~adjacency.any(axis=1)))
    components = 0
    for node in range(len(seen)):
        if seen[node]:
            continue
        components += 1
        queue = [node]
        seen[node] = True
        while queue:
            neighbors = np.flatnonzero(adjacency[queue.pop()] & ~seen)
            seen[neighbors] = True
            queue.extend(neighbors.tolist())
    return components, isolated


def _read_matrix(path: Path) -> tuple[np.ndarray | None, int, int, str | None]:
    """Read the original CSV without altering weights or silently filling cells."""
    try:
        payload = path.read_bytes()
        if not payload.strip():
            return None, 0, 0, "empty_csv"
        matrix = np.loadtxt(io.BytesIO(payload), delimiter=",", comments=None, dtype=np.float64, ndmin=2, encoding="utf-8-sig")
        line_count = payload.count(b"\n") + int(not payload.endswith(b"\n"))
        if matrix.shape[0] != line_count:
            return None, 0, 0, "empty_or_malformed_csv_row"
        if not matrix.size:
            return None, 0, 0, "empty_csv"
        return matrix, 0, 0, None
    except (ValueError, UnicodeError):
        rows, widths = [], set()
        blanks = malformed = 0
        try:
            with path.open(encoding="utf-8-sig", newline="") as stream:
                for row in csv.reader(stream):
                    if not row:
                        return None, blanks, malformed, "empty_csv_row"
                    widths.add(len(row))
                    parsed = []
                    for cell in row:
                        if not cell.strip():
                            blanks += 1
                            parsed.append(float("nan"))
                        else:
                            try:
                                parsed.append(float(cell))
                            except ValueError:
                                malformed += 1
                                parsed.append(float("nan"))
                    rows.append(parsed)
        except (OSError, UnicodeError):
            return None, blanks, malformed, "unreadable_csv"
        if not rows or len(widths) != 1:
            return None, blanks, malformed, "ragged_or_empty_csv"
        return np.asarray(rows, dtype=np.float64), blanks, malformed, "fallback_numeric_parse"
    except OSError:
        return None, 0, 0, "unreadable_csv"


def _matrix_qc(path: Path, family: str, atlas: str, participant: str, session: int, measure: str,
               expected_dimension: int | None = None) -> tuple[dict[str, Any], np.ndarray | None]:
    matrix, blank_count, malformed_count, parse_note = _read_matrix(path)
    row = {
        "participant_id": participant, "tractography_family": family, "atlas_id": atlas,
        "session": session, "measure": measure, "matrix_file": path.name,
        "file_bytes": path.stat().st_size, "sha256": sha256_file(path), "expected_dimension": expected_dimension,
        "matrix_rows": None, "matrix_columns": None, "is_square": False,
        "blank_cells": blank_count, "malformed_cells": malformed_count,
        "missing_values": None, "nonfinite_cells": None, "negative_weights": None,
        "all_zero": None, "diagonal_nonzero_count": None, "diagonal_max_abs": None,
        "symmetry_max_abs_error": None, "exactly_symmetric": None,
        "density_positive_undirected": None, "connected_components_union_positive_edges": None,
        "isolated_nodes": None, "edge_positive_count_upper_triangle": None,
        "node_strength_mean": None, "parse_note": parse_note,
    }
    failures, warnings = [], []
    if matrix is None:
        failures.append("matrix_unreadable_or_ragged")
    else:
        nrow, ncol = matrix.shape
        row.update(matrix_rows=nrow, matrix_columns=ncol, is_square=nrow == ncol)
        row["missing_values"] = int(np.isnan(matrix).sum())
        row["nonfinite_cells"] = int((~np.isfinite(matrix)).sum())
        row["negative_weights"] = int((matrix < 0).sum())
        if nrow != ncol or nrow == 0:
            failures.append("not_nonempty_square")
        if expected_dimension is not None and matrix.shape != (expected_dimension, expected_dimension):
            failures.append("wrong_atlas_dimension")
        if row["nonfinite_cells"]:
            failures.append("nonfinite_values")
        if row["negative_weights"]:
            failures.append("negative_weights")
        if blank_count or malformed_count:
            failures.append("missing_or_malformed_cells")
        if nrow == ncol and nrow and not row["nonfinite_cells"]:
            diagonal = np.diag(matrix)
            row["all_zero"] = not bool(np.any(matrix))
            row["diagonal_nonzero_count"] = int(np.count_nonzero(diagonal))
            row["diagonal_max_abs"] = float(np.max(np.abs(diagonal)))
            row["symmetry_max_abs_error"] = float(np.max(np.abs(matrix - matrix.T)))
            row["exactly_symmetric"] = bool(np.array_equal(matrix, matrix.T))
            if row["all_zero"]:
                failures.append("all_zero")
            if row["diagonal_nonzero_count"]:
                failures.append("nonzero_diagonal")
            if not row["exactly_symmetric"]:
                failures.append("asymmetric")
            upper = matrix[np.triu_indices(nrow, 1)]
            positive = upper[upper > 0]
            row["edge_positive_count_upper_triangle"] = int(positive.size)
            row["density_positive_undirected"] = float(positive.size / max(1, nrow * (nrow - 1) / 2))
            components, isolated = _components(matrix)
            row["connected_components_union_positive_edges"] = components
            row["isolated_nodes"] = isolated
            if isolated:
                warnings.append("isolated_nodes")
            if components > 1:
                warnings.append("disconnected_components")
            strengths = matrix.sum(axis=1) - diagonal
            row["node_strength_mean"] = float(strengths.mean())
            row.update(_percentiles(strengths, "node_strength"))
            row.update(_percentiles(positive, "positive_upper_edge_weight"))
    row["hard_failures"] = ";".join(failures)
    row["descriptive_warnings"] = ";".join(warnings)
    row["qc_status"] = "FAIL" if failures else "PASS"
    row["qc_valid_finite_square_nonnegative"] = not failures
    return row, matrix


def _load_region_labels(path: Path) -> dict[str, list[str]]:
    from openpyxl import load_workbook

    workbook = load_workbook(path, read_only=True, data_only=True)
    results: dict[str, list[str]] = {}
    for sheet in workbook.worksheets:
        labels = []
        for row in sheet.iter_rows(values_only=True):
            value = row[0] if row else None
            if value is None:
                continue
            label = str(value).strip().strip("'\"")
            if label:
                labels.append(label)
        results[sheet.title] = labels
    return results


def _region_key(label: str) -> str:
    return re.sub(r"\s+", " ", label.strip().strip("'\"")).casefold()


def _canonical_roi(label: str) -> tuple[str, str, str, str]:
    """Translate only the observed hemisphere-aware Desikan-Killiany conventions."""
    name = _region_key(label)
    cortical = re.fullmatch(r"(l|r)\.(.+)", name)
    if cortical:
        side, region = cortical.groups()
        return f"ctx-{side}h-{region}", "left" if side == "l" else "right", "cortical", "l./r. -> ctx-lh-/ctx-rh-"
    cortical = re.fullmatch(r"ctx-(lh|rh)-(.+)", name)
    if cortical:
        side, region = cortical.groups()
        return name, "left" if side == "lh" else "right", "cortical", "exact canonical cortical label"
    if name.startswith(("left-", "right-")):
        side, region = name.split("-", 1)
        structures = {"thalamus-proper", "caudate", "putamen", "pallidum", "hippocampus", "amygdala", "accumbens-area"}
        return name, side, "subcortical" if region in structures else "unclassified", "exact normalized label"
    return name, "unknown", "unclassified", "exact normalized label"


def _hemisphere(label: str) -> str:
    return _canonical_roi(label)[1]


def _tissue_class(label: str) -> str:
    return _canonical_roi(label)[2]


def _safe_numeric(value: Any) -> float | None:
    if value is None or not str(value).strip() or str(value).strip().casefold() in DOCUMENTED_MISSING_CODES:
        return None
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def _id_map(all_ids: dict[str, set[str]]) -> tuple[dict[str, dict[str, str]], dict[str, Any]]:
    """Map IDs across sources; collapse leading zeros only absent within-source collisions."""
    ambiguous_numeric: set[str] = set()
    for raw_values in all_ids.values():
        numeric_groups: dict[str, set[str]] = defaultdict(set)
        for raw in raw_values:
            if raw.isdigit():
                numeric_groups[str(int(raw))].add(raw)
        ambiguous_numeric.update(key for key, variants in numeric_groups.items() if len(variants) > 1)
    mappings: dict[str, dict[str, str]] = {}
    for source, raw_values in all_ids.items():
        mapping = {}
        for raw in raw_values:
            if raw.isdigit():
                key = str(int(raw))
                mapping[raw] = f"numeric:{key}" if key not in ambiguous_numeric else f"ambiguous:{raw}"
            else:
                mapping[raw] = f"text:{raw.casefold()}"
        mappings[source] = mapping
    return mappings, {
        "ambiguous_numeric_id_groups": len(ambiguous_numeric),
        "leading_zero_normalization_applied_only_when_unambiguous_within_each_source": True,
        "source_id_counts": {source: len(values) for source, values in all_ids.items()},
    }


def _mask_inventory(mask_root: Path) -> tuple[list[dict[str, Any]], dict[str, set[str]]]:
    rows = []
    ids: set[str] = set()
    duplicates: Counter[str] = Counter()
    for path in sorted(mask_root.rglob("*.nii.gz")):
        match = re.search(r"(?i)(?:^|/)sub[-_]([^/]+)/ses-(\d+)/", path.as_posix())
        participant = canonical_participant_id(match.group(1)) if match else None
        session = int(match.group(2)) if match else None
        if participant:
            if participant in ids:
                duplicates[participant] += 1
            ids.add(participant)
        row: dict[str, Any] = {"participant_id": participant, "session": session, "mask_file": path.name, "compressed_bytes": path.stat().st_size, "sha256": sha256_file(path)}
        try:
            header = _nifti_header(path, inspect_voxels=True)
            row.update({
                "nifti_version": header["version"],
                "dimensions": "x".join(map(str, header["shape"])),
                "ndim": header["ndim"],
                "datatype_code": header["datatype_code"],
                "bitpix": header["bitpix"],
                "voxel_count": header["voxel_count"],
                "nonzero_voxel_count": header["voxel_nonzero_count"],
                "voxel_sizes": json.dumps(header["pixdim"]),
                "qform_code": header["qform_code"],
                "sform_code": header["sform_code"],
                "sform_affine": json.dumps(header["sform_affine"]),
                "qform_affine": json.dumps(header["qform_affine"]),
                "orientation_from_sform": header["orientation_from_sform"],
                "xyzt_units_code": header["xyzt_units_code"],
                "affine_available": header["affine_available"],
                "header_error": None,
                "spatial_metadata_valid": _spatial_header_valid(header),
            })
        except Exception as exc:
            row.update({"header_error": type(exc).__name__, "spatial_metadata_valid": False})
        rows.append(row)
    return rows, {"mask_ids": ids, "duplicate_ids": dict(duplicates)}


def _spatial_header_valid(header: dict[str, Any]) -> bool:
    affine = header["sform_affine"] or header["qform_affine"]
    return bool(
        affine is not None and np.isfinite(affine).all()
        and np.linalg.matrix_rank(np.asarray(affine)[:3, :3]) == 3
        and header["ndim"] == 3 and min(header["shape"]) > 0
        and np.isfinite(header["pixdim"]).all() and min(header["pixdim"]) > 0
    )


def _table_resection(path: Path):
    """Preserve numeric source values and reject ambiguous duplicate columns/regions."""
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream)
        header = next(reader, [])
        if len(header) < 2:
            raise ValueError("Resection table has fewer than two columns")
        ids = [canonical_participant_id(value) for value in header[1:]]
        id_counts = Counter(pid for pid in ids if pid)
        regions, observations = [], defaultdict(lambda: defaultdict(list))
        missing = malformed = outside = nan_cells = 0
        for row in reader:
            if not row:
                continue
            region = row[0].strip().strip("'\"")
            regions.append(region)
            for index, pid in enumerate(ids, start=1):
                if pid is None:
                    continue
                raw = row[index] if index < len(row) else ""
                value = _safe_numeric(raw)
                if value is None:
                    missing += 1
                    token = raw.strip().casefold()
                    nan_cells += token == "nan"
                    malformed += bool(token and token not in {"na", "nan"})
                elif not 0 <= value <= 100:
                    outside += 1
                observations[pid][region].append(value)
    duplicate_regions = len(regions) - len({_canonical_roi(r)[0] for r in regions})
    conflicts = set()
    result = {}
    for pid, by_region in observations.items():
        result[pid] = {}
        for region, values in by_region.items():
            if len(set(values)) > 1:
                conflicts.add(pid)
                result[pid][region] = None
            else:
                result[pid][region] = values[0]
    return regions, result, {
        "participant_columns": len(ids), "unique_participants": len(result),
        "duplicate_participant_columns": sum(count - 1 for count in id_counts.values()),
        "conflicting_duplicate_participants": len(conflicts),
        "region_rows": len(regions), "duplicate_region_names": duplicate_regions,
        "missing_cells": missing, "nan_cells": nan_cells, "malformed_cells": malformed,
        "invalid_out_of_0_100_range_cells": outside,
    }


def _source_paths(root: Path) -> list[Path]:
    return sorted(path for path in root.rglob("*") if path.is_file()
                  and "derived" not in path.relative_to(root).parts
                  and not _is_metadata_member(PurePosixPath(path.relative_to(root).as_posix())))


def _find_source(paths: list[Path], name: str) -> Path | None:
    matches = [path for path in paths if path.name.casefold() == name.casefold()]
    if len(matches) > 1:
        raise ValueError(f"Multiple sources named {name}; resolve release ambiguity")
    return matches[0] if matches else None


def _archive_members(archive: ZipFile):
    return [m for m in archive.infolist() if not m.is_dir()
            and not _is_metadata_member(PurePosixPath(m.filename))]


def _archive_audit(path: Path, scope: str, destination: Path | None = None):
    digest = sha256_file(path)
    with ZipFile(path) as archive:
        members = _archive_members(archive)
        paths = [PurePosixPath(m.filename.replace("\\", "/")) for m in members]
        safe = all(not p.is_absolute() and ".." not in p.parts and "\x00" not in str(p) for p in paths)
        duplicate_names = len(paths) - len(set(paths))
        symlinks = sum(((m.external_attr >> 16) & 0o170000) == 0o120000 for m in members)
        encrypted = sum(bool(m.flag_bits & 1) for m in members)
        valid = archive.testzip() is None and safe and not duplicate_names and not symlinks and not encrypted
        mismatches = 0
        if destination is not None and safe and not symlinks:
            root = destination.resolve()
            for member, relative in zip(members, paths):
                target = destination.joinpath(*relative.parts)
                if (not target.is_file() or target.is_symlink() or root not in target.resolve().parents
                        or target.stat().st_size != member.file_size):
                    mismatches += 1
                    continue
                crc = 0
                with target.open("rb") as stream:
                    for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                        crc = zlib.crc32(chunk, crc)
                mismatches += crc != member.CRC
            extracted_files = sum(1 for p in destination.rglob("*") if p.is_file())
            mismatches += max(0, extracted_files - len(members))
        return {"archive": path.name, "scope": scope, "compressed_bytes": path.stat().st_size,
                "uncompressed_bytes": sum(m.file_size for m in members), "sha256": digest,
                "integrity": "PASS" if valid and not mismatches else "FAIL",
                "file_count": len(members), "entries": len(archive.infolist()), "safe_paths": safe,
                "duplicate_member_paths": duplicate_names, "symlink_members": symlinks,
                "encrypted_members": encrypted, "extracted_crc_or_size_mismatches": mismatches,
                "macos_metadata_entries": sum(_is_metadata_member(PurePosixPath(m.filename)) for m in archive.infolist())}


def _ensure_extracted(path: Path, destination: Path) -> None:
    """Stage new extraction safely; reuse existing tree only after archive verification."""
    if destination.exists():
        return
    with ZipFile(path) as archive:
        declared = sum(m.file_size for m in _archive_members(archive))
    if shutil.disk_usage(destination.parent).free < declared + 1024**3:
        raise OSError("Insufficient free space for safe archive extraction")
    with tempfile.TemporaryDirectory(prefix="extract-", dir=destination.parent) as temporary:
        stage = Path(temporary) / "payload"
        safe_extract_zip(path, stage, max_uncompressed_bytes=declared)
        stage.rename(destination)


def _extract_release(source_paths: list[Path], output_root: Path):
    extracted = output_root / "extracted"
    extracted.mkdir(exist_ok=True)
    network_root = extracted / "networks"
    network_root.mkdir(exist_ok=True)
    outer = extracted / "networks_outer"
    masks = extracted / "masks"
    archive_rows = []
    missing = []
    for name, dest in (("networks.zip", outer), ("masks.zip", masks)):
        source = _find_source(source_paths, name)
        if source is None:
            missing.append(name)
            continue
        _ensure_extracted(source, dest)
        row = _archive_audit(source, "source_zip", dest)
        archive_rows.append(row)
        if row["integrity"] != "PASS":
            raise ValueError(f"Archive or existing derived extraction failed verification: {name}")
    if "networks.zip" in missing:
        outer = extracted / "missing_networks_outer"
        network_root = extracted / "missing_networks"
    if "masks.zip" in missing:
        masks = extracted / "missing_masks"
    for nested in sorted(outer.rglob("*.zip")):
        if nested.name.startswith("._"):
            continue
        destination = network_root / nested.stem
        _ensure_extracted(nested, destination)
        row = _archive_audit(nested, "nested_network_zip", destination)
        archive_rows.append(row)
        if row["integrity"] != "PASS":
            raise ValueError("Nested archive or derived extraction failed verification")
    verified = {row["archive"] for row in archive_rows if row["scope"] == "source_zip"}
    for archive in (p for p in source_paths if p.suffix.casefold() == ".zip" and p.name not in verified):
        archive_rows.append(_archive_audit(archive, "additional_source_zip"))
    return network_root, masks, archive_rows, missing


def _dataset_inventory(source_paths: list[Path], archive_rows: list[dict[str, Any]], root: Path):
    rows = []
    hashes = defaultdict(list)
    by_archive = {row["archive"]: row for row in archive_rows if row["scope"] != "nested_network_zip"}
    for path in source_paths:
        archive = by_archive.get(path.name, {})
        checksum = archive.get("sha256") or sha256_file(path)
        relative = path.relative_to(root).as_posix()
        hashes[checksum].append(relative)
        rows.append({"path": relative, "filename": path.name, "format": path.suffix.lstrip("."),
                     "compressed_bytes": path.stat().st_size, "uncompressed_bytes": archive.get("uncompressed_bytes", path.stat().st_size),
                     "sha256": checksum, "file_count": archive.get("file_count", 1),
                     "archive_integrity": archive.get("integrity", "not_applicable"),
                     "documentation_available": path.suffix.casefold() in {".pdf", ".md", ".txt"}})
    return rows, {"source_file_count": len(rows), "duplicate_content_groups": sum(len(v) > 1 for v in hashes.values()),
                  "raw_directory_present": (root / "raw").is_dir()}


def _network_paths(network_root: Path) -> Iterable[tuple[Path, str, str, str, int, str]]:
    pattern = re.compile(r"(?i)^(sub[-_].+?)_ses-(\d+)_.*_(CountScaled|Count|MeanFA|MeanMD|MeanLength)\.csv$")
    atlas_pattern = re.compile(r"Lausanne-(36|60|125|250)(-Dilated)?", re.IGNORECASE)
    if not network_root.exists():
        return
    for path in sorted(network_root.rglob("*.csv")):
        parts = path.relative_to(network_root).parts
        matches = [atlas_pattern.fullmatch(part) for part in parts[:-1]]
        atlases = [match for match in matches if match]
        match = pattern.fullmatch(path.name)
        if len(atlases) != 1 or not match:
            continue
        atlas_match = atlases[0]
        atlas = f"Lausanne-{atlas_match.group(1)}" + ("-Dilated" if atlas_match.group(2) else "")
        participant = canonical_participant_id(match.group(1))
        if participant:
            yield path, parts[0], atlas, participant, int(match.group(2)), match.group(3)


def _atlas_alias(atlas: str) -> str:
    match = re.search(r"Lausanne[-_](36|60|125|250)", atlas, re.IGNORECASE)
    if not match:
        return "unknown"
    scale = match.group(1)
    return f"scale{scale}"


def _matrix_job(job):
    path, family, atlas, participant, session, measure, dimension = job
    row, matrix = _matrix_qc(path, family, atlas, participant, session, measure, dimension)
    # Retain only small, valid primary matrices for plotting; no large arrays cross processes.
    keep = (atlas == PRIMARY_ATLAS and measure == PRIMARY_MEASURE and row['qc_status'] == 'PASS')
    return row, matrix if keep else None


def _audit_matrices(network_root: Path, labels_by_sheet: dict, workers: int):
    paths = list(_network_paths(network_root))
    seen_paths = {path for path, *_ in paths}
    unparsed = [p for p in sorted(network_root.rglob('*.csv')) if p not in seen_paths]
    jobs = [(*item, ATLAS_DIMS.get(_atlas_alias(item[2]))) for item in paths]
    keys = Counter((f, a, p, s, m) for _, f, a, p, s, m in paths)
    rows, primary_matrices = [], []
    def consume(results):
        for index, (row, matrix) in enumerate(results, 1):
            identity = tuple(row[k] for k in ('tractography_family', 'atlas_id', 'participant_id', 'session', 'measure'))
            if keys[identity] > 1:
                row['hard_failures'] = ';'.join(filter(None, (row['hard_failures'], 'duplicate_matrix_identity')))
                row['qc_status'] = 'FAIL'
                row['qc_valid_finite_square_nonnegative'] = False
                matrix = None
            row['matrix_path'] = paths[index - 1][0].relative_to(network_root).as_posix()
            rows.append(row)
            if matrix is not None:
                primary_matrices.append((row, matrix))
            if index % 1000 == 0 or index == len(jobs):
                print(f'M1.1 matrix QC {index:,}/{len(jobs):,}', flush=True)
    if workers > 1 and jobs:
        with ProcessPoolExecutor(max_workers=workers) as executor:
            consume(executor.map(_matrix_job, jobs, chunksize=16))
    else:
        consume(map(_matrix_job, jobs))
    for p in unparsed:
        rows.append({'matrix_path': p.relative_to(network_root).as_posix(), 'matrix_file': p.name,
                     'file_bytes': p.stat().st_size, 'qc_status': 'FAIL', 'hard_failures': 'unrecognized_matrix_path',
                     'qc_valid_finite_square_nonnegative': False})
    return rows, primary_matrices, len(unparsed)


def _roi_crosswalk(labels_by_sheet: dict, regions: list[str], matrix_rows: list[dict]):
    """Explicit name-based crosswalk with independent matrix-shape and mapping validation."""
    region_groups = defaultdict(list)
    for i, label in enumerate(regions):
        region_groups[_canonical_roi(label)[0]].append((i, label))
    grouped = defaultdict(list)
    for row in matrix_rows:
        if row.get('atlas_id'):
            grouped[(row['tractography_family'], row['atlas_id'])].append(row)
    crosswalk, summaries = [], []
    for (family, atlas), rows in sorted(grouped.items()):
        scale = _atlas_alias(atlas)
        labels = labels_by_sheet.get(scale, [])
        label_keys = Counter(_canonical_roi(label)[0] for label in labels)
        matched = set()
        for index, raw_label in enumerate(labels):
            key, side, tissue, rule = _canonical_roi(raw_label)
            candidates = region_groups.get(key, [])
            unique = len(candidates) == 1 and label_keys[key] == 1 and side != 'unknown'
            target_index, target_label = candidates[0] if unique else (None, None)
            if unique and _canonical_roi(target_label)[1] == side:
                matched.add(key)
                status = 'LEXICAL_MATCH_ANATOMY_PENDING'
            else:
                status = 'DUPLICATE_OR_UNMATCHED'
                target_index = target_label = None
            crosswalk.append({'crosswalk_version': CROSSWALK_VERSION, 'tractography_family': family,
                'atlas_id': atlas, 'original_connectivity_label': raw_label, 'original_resection_label': target_label,
                'canonical_roi_label': key, 'hemisphere': side, 'original_matrix_index': index,
                'mapped_matrix_index': target_index, 'resection_row_index': target_index,
                'tissue_class': tissue, 'mapping_rule': rule, 'validation_status': status,
                'anatomical_equivalence': 'PENDING matched parcel volumes and overlay'})
        for key, targets in region_groups.items():
            if key not in matched:
                for index, label in targets:
                    crosswalk.append({'crosswalk_version': CROSSWALK_VERSION, 'tractography_family': family,
                        'atlas_id': atlas, 'original_connectivity_label': None, 'original_resection_label': label,
                        'canonical_roi_label': key, 'hemisphere': _canonical_roi(label)[1],
                        'original_matrix_index': None, 'mapped_matrix_index': None, 'resection_row_index': index,
                        'tissue_class': _canonical_roi(label)[2], 'mapping_rule': 'no unique connectivity match',
                        'validation_status': 'UNMATCHED_RESECTION_REGION', 'anatomical_equivalence': 'PENDING'})
        dimensions = Counter(f"{row['matrix_rows']}x{row['matrix_columns']}" for row in rows)
        dimension_matches = bool(labels) and all(row['matrix_rows'] == len(labels) and row['matrix_columns'] == len(labels) for row in rows)
        exact = sum(1 for key in labels if _region_key(key) in {_region_key(r) for r in regions})
        full_match = bool(labels) and len(matched) == len(labels) == len(regions) and len(label_keys) == len(labels) and len(region_groups) == len(regions)
        atlas_size_compatible = len(labels) == ATLAS_DIMS.get(scale)
        summaries.append({'summary_row': True, 'tractography_family': family, 'atlas_id': atlas,
            'label_sheet': scale, 'matrix_label_count': len(labels), 'matrix_dimensions': json.dumps(dimensions),
            'expected_matrix_dimension': ATLAS_DIMS.get(scale), 'dimension_matches_label_count': dimension_matches,
            'exact_untranslated_matches': exact, 'matched_roi_count': len(matched),
            'unmatched_roi_count': len(labels) - len(matched), 'resection_labels_unmatched': len(region_groups) - len(matched),
            'duplicate_atlas_labels': len(labels) - len(label_keys), 'duplicate_resection_labels': len(regions) - len(region_groups),
            'left_label_count': sum(_hemisphere(label) == 'left' for label in labels),
            'right_label_count': sum(_hemisphere(label) == 'right' for label in labels),
            'cortical_count': sum(_tissue_class(label) == 'cortical' for label in labels),
            'subcortical_count': sum(_tissue_class(label) == 'subcortical' for label in labels),
            'full_lexical_mapping': full_match, 'atlas_size_compatible': atlas_size_compatible,
            'status': 'LEXICAL_PASS_ANATOMY_PENDING' if full_match and atlas_size_compatible else 'INCOMPLETE_LEXICAL_MAPPING',
            'ordering_evidence': 'Provider explicitly supplies workbook in matrix order; mapped index is resection-table order.',
            'anatomical_equivalence': 'PENDING, including dilated boundaries' if atlas.endswith('Dilated') else 'PENDING matching atlas volumes'})
    return crosswalk, summaries


def _fractions(raw: float | None) -> tuple[float | None, float | None]:
    """Both conditional interpretations, with unknown/out-of-range kept explicit."""
    if raw is None or not math.isfinite(raw):
        return None, None
    return raw if 0 <= raw <= 1 else None, raw / 100 if 0 <= raw <= 100 else None


def _clinical_records(path: Path | None, *, outcomes: bool = False):
    if path is None:
        return [], {}, set(), {'rows': 0, 'unique_ids': 0, 'duplicate_rows': 0, 'conflicting_duplicate_ids': 0, 'missing_id_rows': 0}
    # Only documented non-endpoint fields enter the ordinary clinical path.
    with path.open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.reader(stream)
        headers = next(reader, [])
    excluded = [h.strip() for h in headers if re.search(r'ilae|engel|outcome|follow.?up', h, re.I)]
    headers, rows = _read_csv(path, excluded_columns=excluded)
    grouped = defaultdict(list)
    for row in rows:
        pid = canonical_participant_id(row.get('ID'))
        if pid is not None:
            grouped[pid].append({k: v for k, v in row.items() if k != 'ID'})
    conflicts, records = set(), {}
    for pid, candidates in grouped.items():
        # Compare all non-endpoint columns; conflicting records remain unresolved.
        if any(candidate != candidates[0] for candidate in candidates[1:]):
            conflicts.add(pid)
        else:
            records[pid] = candidates[0]
    counts = {'rows': len(rows), 'unique_ids': len(grouped), 'duplicate_rows': sum(len(v)-1 for v in grouped.values()),
        'duplicate_ids': sum(len(v)>1 for v in grouped.values()), 'conflicting_duplicate_ids': len(conflicts),
        'missing_id_rows': sum(canonical_participant_id(row.get('ID')) is None for row in rows)}
    return headers, records, set(grouped), counts | {'conflict_ids': conflicts, 'row_counts': {k: len(v) for k, v in grouped.items()}}


def _anatomical_inputs(data_root: Path):
    """Match explicitly named preoperative T1 and Lausanne-36 label volumes by ID/session.

    Raw BIDS T1w from the release is preoperative. Generic atlas maps, DWI/FLAIR,
    postoperative scans and unmatched sessions cannot establish paired availability.
    """
    t1, parcellation, freesurfer = defaultdict(list), defaultdict(list), defaultdict(list)
    for path in _source_paths(data_root):
        low = path.name.casefold()
        match = re.search(r'(?:^|/)sub[-_]([^/]+)(?:/ses-(\d+))?/', path.relative_to(data_root).as_posix(), re.I)
        if not match:
            continue
        pid = canonical_participant_id(match.group(1))
        session = int(match.group(2)) if match.group(2) else None
        if not pid:
            continue
        if path.name.endswith(('.nii', '.nii.gz', '.mgz')):
            file_id = re.match(r'sub[-_]([^_]+)_', path.name, re.I)
            if file_id and canonical_participant_id(file_id.group(1)) != pid:
                continue
            if re.search(r'(?:^|_)t1w\.nii(?:\.gz)?$', low) and 'post' not in low:
                t1[pid].append((session, path))
            if re.search(r'lausanne[-_]?36(?!\d)|myparc[-_]?36(?!\d)', low) and 'dilated' not in low:
                parcellation[pid].append((session, path))
            if low in {'orig.mgz', 'brain.mgz', 'aparc+aseg.mgz'}:
                freesurfer[pid].append((session, path))
    paired = {}
    for pid in t1.keys() & parcellation.keys():
        pairs = [(session, image, atlas) for session, image in t1[pid] for atlas_session, atlas in parcellation[pid]
                 if session == atlas_session]
        if len(pairs) == 1:
            paired[pid] = pairs[0]
    return {'t1': dict(t1), 'parcellation': dict(parcellation), 'freesurfer': dict(freesurfer), 'paired': paired}


def _safe_available(value) -> bool:
    return value is not None and bool(str(value).strip()) and str(value).strip().casefold() not in {'na', 'nan', 'none', 'null'}


def _cohort_sets(patient_rows: list[dict]):
    patients = [r for r in patient_rows if r['cohort'] == 'epilepsy']
    keys = lambda field: {r['participant_key'] for r in patients if r.get(field) is True}
    a = keys('has_valid_primary_connectome') & keys('has_compatible_ordered_roi_labels') & keys('complete_positive_resection_both_interpretations') & keys('has_year1_followup_availability_only') & (keys('identity_resolved'))
    b = a & keys('has_resection_mask_file')
    c = b & keys('has_matching_anatomical_pair') & keys('mask_spatial_metadata_valid')
    d = c & keys('anatomical_overlay_reviewed')
    return {'A_candidate_structural_resection_year1': a, 'B_plus_matched_mask': b,
            'C_plus_T1_and_matching_parcellation': c, 'D_plus_reviewed_anatomical_alignment': d}


def _independent_cohort_counts(patient_rows):
    """Row-wise recomputation, independent of the set intersection implementation."""
    counts = Counter(A_candidate_structural_resection_year1=0, B_plus_matched_mask=0,
                     C_plus_T1_and_matching_parcellation=0, D_plus_reviewed_anatomical_alignment=0)
    for row in patient_rows:
        if row['cohort'] != 'epilepsy' or not all(row.get(field) is True for field in (
            'has_valid_primary_connectome', 'has_compatible_ordered_roi_labels',
            'complete_positive_resection_both_interpretations', 'has_year1_followup_availability_only', 'identity_resolved')):
            continue
        counts['A_candidate_structural_resection_year1'] += 1
        if not row['has_resection_mask_file']:
            continue
        counts['B_plus_matched_mask'] += 1
        if not row['has_matching_anatomical_pair'] or not row['mask_spatial_metadata_valid']:
            continue
        counts['C_plus_T1_and_matching_parcellation'] += 1
        if row['anatomical_overlay_reviewed']:
            counts['D_plus_reviewed_anatomical_alignment'] += 1
    return dict(counts)


def _network_groups(matrix_rows, mappings, epilepsy_keys, control_keys):
    groups = defaultdict(list)
    for row in matrix_rows:
        if row.get('participant_id'):
            row['participant_key'] = mappings['networks'][row['participant_id']]
            key = row['participant_key']
            row['cohort'] = 'epilepsy' if key in epilepsy_keys else 'healthy_control' if key in control_keys else 'unmatched'
            groups[(row['tractography_family'], row['atlas_id'], row['measure'])].append(row)
    result = []
    family_ids = defaultdict(set)
    for (family, _, _), rows in groups.items():
        family_ids[family].update(r['participant_key'] for r in rows)
    for (family, atlas, measure), rows in sorted(groups.items()):
        valid = [row for row in rows if row['qc_status'] == 'PASS']
        participants = {r['participant_key'] for r in rows}
        valid_ids = {r['participant_key'] for r in valid}
        summary = {'summary_row': False, 'tractography_family': family, 'atlas_id': atlas, 'measure': measure,
                   'matrix_file_count': len(rows), 'unique_participant_count': len(participants),
                   'epilepsy_participant_count': len(participants & epilepsy_keys), 'control_participant_count': len(participants & control_keys),
                   'valid_matrix_count': len(valid), 'valid_participant_count': len(valid_ids),
                   'valid_epilepsy_participant_count': len(valid_ids & epilepsy_keys),
                   'valid_control_participant_count': len(valid_ids & control_keys),
                   'missing_participants_relative_to_family': len(family_ids[family] - participants),
                   'invalid_matrix_count': len(rows) - len(valid),
                   'matrices_with_warnings': sum(bool(r['descriptive_warnings']) for r in valid),
                   'shape_counts': json.dumps(Counter(f"{r['matrix_rows']}x{r['matrix_columns']}" for r in rows)),
                   'hard_failure_counts': json.dumps(Counter(reason for r in rows for reason in r['hard_failures'].split(';') if reason)),
                   'warning_counts': json.dumps(Counter(reason for r in rows for reason in r['descriptive_warnings'].split(';') if reason))}
        for field in ('density_positive_undirected', 'node_strength_mean', 'positive_upper_edge_weight_p50',
                      'symmetry_max_abs_error', 'diagonal_max_abs', 'isolated_nodes', 'connected_components_union_positive_edges'):
            values = [r[field] for r in valid if r.get(field) is not None]
            summary.update(_percentiles(values, field))
        result.append(summary)
    return result


def _resection_analysis(regions, values, mappings, epilepsy_keys):
    rows, region_summary, patient_summary = [], [], {}
    distributions = defaultdict(list)
    complete_positive = {'fraction': set(), 'percent': set()}
    thresholds = {interpretation: Counter() for interpretation in complete_positive}
    for pid, series in values.items():
        key = mappings['regional_resection'][pid]
        original = [series.get(region) for region in regions]
        converted = [_fractions(value) for value in original]
        by_unit = {'fraction': [pair[0] for pair in converted], 'percent': [pair[1] for pair in converted]}
        summary = {'participant_id': pid, 'participant_key': key, 'row_type': 'participant_summary',
                   'known_source_values': sum(value is not None for value in original),
                   'positive_source_values': sum(value is not None and value > 0 for value in original),
                   'zero_source_values': sum(value == 0 for value in original), 'source_region_count': len(regions)}
        for interpretation, fractions in by_unit.items():
            known = [v for v in fractions if v is not None]
            complete = bool(fractions) and len(known) == len(fractions) and len({_canonical_roi(r)[0] for r in regions}) == len(regions)
            positive = any(v > 0 for v in known)
            summary[f'complete_{interpretation}'] = complete
            summary[f'positive_{interpretation}'] = positive
            if key in epilepsy_keys:
                distributions[interpretation].extend(v for v in known if v > 0)
                if complete and positive:
                    complete_positive[interpretation].add(key)
                    for threshold in (.25, .50, .75):
                        thresholds[interpretation][threshold] += max(known) < threshold
        summary['complete_positive_both_interpretations'] = bool(summary['complete_fraction'] and summary['positive_fraction'] and summary['complete_percent'] and summary['positive_percent'])
        patient_summary[key] = summary
        rows.append(summary)
        for region, raw, (as_fraction, as_percent) in zip(regions, original, converted, strict=True):
            rows.append({'row_type': 'regional_value', 'participant_id': pid, 'participant_key': key, 'region': region,
                         'original_resection_value': raw, 'fraction_if_source_fraction': as_fraction,
                         'fraction_if_source_percent': as_percent, 'units_status': 'UNRESOLVED',
                         'value_status': 'unknown' if raw is None else 'recorded_zero' if raw == 0 else 'recorded'})
    for region in regions:
        cells = [series.get(region) for pid, series in values.items() if mappings['regional_resection'][pid] in epilepsy_keys]
        known = [value for value in cells if value is not None]
        region_summary.append({'row_type': 'regional_summary', 'region': region,
            'patients_with_known_value': len(known), 'patients_affected_count': sum(value > 0 for value in known),
            'recorded_zero_count': sum(value == 0 for value in known)})
    threshold_rows = []
    for unit in complete_positive:
        denominator = len(complete_positive[unit])
        for threshold in (.25, .50, .75):
            count = thresholds[unit][threshold]
            threshold_rows.append({'flow_type': 'threshold_sensitivity', 'stage': 'largest_overlap_fallback',
                'interpretation': unit, 'threshold': threshold, 'fallback_count': count,
                'denominator': denominator, 'fallback_proportion': count / denominator if denominator else None,
                'criterion': 'Complete positive epilepsy resection records for this interpretation'})
    known_patients = [r for key, r in patient_summary.items() if key in epilepsy_keys and r['known_source_values']]
    positive_raw = distributions['fraction']
    statistics = {'patients_with_any_known_resection': len(known_patients),
                  'patients_complete_both_interpretations': sum(r['complete_fraction'] and r['complete_percent'] for r in known_patients),
                  'patients_complete_positive_both_interpretations': len(complete_positive['fraction'] & complete_positive['percent']),
                  'complete_all_zero_patients': sum(r['complete_fraction'] and not r['positive_fraction'] for r in known_patients),
                  'patients_with_multiple_positive_regions': sum(r['positive_source_values'] > 1 for r in known_patients),
                  'patients_with_positive_regions': sum(r['positive_source_values'] > 0 for r in known_patients),
                  'unknown_regional_cells': sum(len(regions)-r['known_source_values'] for key,r in patient_summary.items() if key in epilepsy_keys),
                  'raw_values_range': [min((v for series in values.values() for v in series.values() if v is not None), default=None),
                                       max((v for series in values.values() for v in series.values() if v is not None), default=None)],
                  'positive_values_if_fraction': _percentiles(positive_raw, 'fraction'),
                  'positive_values_if_percent': _percentiles(distributions['percent'], 'fraction'),
                  'affected_region_count': _percentiles([r['positive_source_values'] for r in known_patients], 'affected_regions')}
    return rows + region_summary, region_summary, patient_summary, distributions, threshold_rows, statistics


def _participant_rows(mappings, metadata, controls, endpoint_flags, matrix_rows, mask_rows, anatomy,
                      resection_summary, roi_summaries, metadata_stats, control_stats):
    by_source = {source: defaultdict(list) for source in mappings}
    for source, mapping in mappings.items():
        for original, key in mapping.items():
            by_source[source][key].append(original)
    all_keys = set().union(*(set(v) for v in by_source.values()))
    networks_by_key, masks_by_key = defaultdict(list), defaultdict(list)
    for row in matrix_rows:
        if row.get('participant_id'):
            networks_by_key[mappings['networks'][row['participant_id']]].append(row)
    for row in mask_rows:
        if row.get('participant_id'):
            masks_by_key[mappings['masks'][row['participant_id']]].append(row)
    compatible = {(r['tractography_family'], r['atlas_id']) for r in roi_summaries if r['full_lexical_mapping'] and r['atlas_size_compatible']}
    patient_rows = []
    for key in sorted(all_keys):
        sources = {s: by_source[s].get(key, []) for s in by_source}
        ep, hc = sources['epilepsy_metadata'], sources['healthy_controls']
        cohort = 'epilepsy' if ep else 'healthy_control' if hc else 'unmatched'
        pid = (ep or hc or sources['networks'] or sources['regional_resection'] or sources['masks'] or [key])[0]
        clinical = metadata.get(pid, {}) if ep else controls.get(pid, {})
        conflict = pid in metadata_stats.get('conflict_ids', set()) or pid in control_stats.get('conflict_ids', set())
        identity_resolved = not key.startswith('ambiguous:') and not (ep and hc) and not conflict
        matrices = networks_by_key[key]
        valid = [r for r in matrices if r['qc_status'] == 'PASS']
        primary = [r for r in valid if (r['tractography_family'], r['atlas_id'], r['measure']) == (PRIMARY_FAMILY, PRIMARY_ATLAS, PRIMARY_MEASURE)]
        primary_sessions = {r['session'] for r in primary}
        primary_usable = len(primary) == 1
        labels_compatible = primary_usable and (PRIMARY_FAMILY, PRIMARY_ATLAS) in compatible
        any_compatible = any((r['tractography_family'], r['atlas_id']) in compatible for r in valid)
        masks = masks_by_key[key]
        mask_sessions = {r['session'] for r in masks if r.get('session') is not None}
        valid_mask = len(masks) == 1 and masks[0].get('spatial_metadata_valid') is True and (masks[0].get('nonzero_voxel_count') or 0) > 0
        region = resection_summary.get(key, {})
        flags = endpoint_flags.get(pid, {}) if ep else {}
        anatomical_ids = sources['anatomy']
        t1 = [(s, str(p)) for aid in anatomical_ids for s, p in anatomy['t1'].get(aid, [])]
        atlas_maps = [(s, str(p)) for aid in anatomical_ids for s, p in anatomy['parcellation'].get(aid, [])]
        pairs = [anatomy['paired'][aid] for aid in anatomical_ids if aid in anatomy['paired']]
        paired = len(pairs) == 1 and valid_mask and pairs[0][0] in mask_sessions
        row = {'participant_key': key, 'participant_id': pid, 'cohort': cohort, 'identity_resolved': identity_resolved,
               **{f'{source}_ids': json.dumps(ids) for source, ids in sources.items()},
               'metadata_duplicate_rows': max(0, metadata_stats.get('row_counts', {}).get(pid, 0)-1) if ep else max(0, control_stats.get('row_counts', {}).get(pid, 0)-1),
               'metadata_duplicate_conflict': conflict, 'has_connectome_any_family': bool(matrices),
               'has_any_valid_connectivity_matrix': bool(valid), 'has_valid_primary_connectome': primary_usable,
               'has_any_compatible_roi_labels': any_compatible, 'has_compatible_ordered_roi_labels': labels_compatible,
               'primary_network_family': PRIMARY_FAMILY, 'primary_atlas': PRIMARY_ATLAS, 'primary_measure': PRIMARY_MEASURE,
               'primary_network_sessions': json.dumps(sorted(primary_sessions)), 'mask_sessions': json.dumps(sorted(mask_sessions)),
               'network_mask_session_number_agrees': bool(primary_sessions & mask_sessions) if primary_sessions and mask_sessions else None,
               'has_regional_resection_table_row': bool(region), 'has_regional_resection_percentages': bool(region.get('known_source_values', 0)),
               'regional_resection_known_fraction_count': region.get('known_source_values', 0),
               'regional_resection_affected_region_count': region.get('positive_source_values', 0),
               'regional_resection_complete_coverage': bool(region.get('complete_fraction') and region.get('complete_percent')),
               'complete_positive_resection_both_interpretations': bool(region.get('complete_positive_both_interpretations')),
               'regional_resection_all_known_zero': bool(region.get('complete_fraction') and not region.get('positive_fraction')),
               'has_resection_mask_file': bool(masks), 'mask_spatial_metadata_valid': valid_mask,
               'has_year1_followup_availability_only': flags.get('ILAE_Year1'), 'has_year2_followup_availability_only': flags.get('ILAE_Year2'),
               'has_preoperative_t1_file': bool(t1), 'has_matching_parcellation_map': bool(atlas_maps),
               'has_matching_anatomical_pair': paired, 'anatomical_overlay_reviewed': False,
               'explicit_mri_lesion_status_available': False, 'epilepsy_duration_exact_available': False}
        for col, name in CLINICAL_FIELDS:
            row[name + '_available'] = _safe_available(clinical.get(col)) if identity_resolved else False
        patient_rows.append(row)
    return patient_rows


CLINICAL_FIELDS = [('Sex', 'sex'), ('Binned_Age_at_Scan', 'age_at_scan_binned'),
                   ('Binned_Age_at_Surgery', 'age_at_surgery_binned'), ('Binned_Onset_Age', 'age_at_onset_binned'),
                   ('FUS', 'focal_unaware_seizure_history'), ('fqFUS', 'focal_unaware_frequency'),
                   ('FBTCS', 'focal_to_bilateral_tonic_clonic_history'), ('fqFBTCS', 'focal_to_bilateral_frequency'),
                   ('SE', 'status_epilepticus_history'), ('Op_Side', 'surgical_hemisphere'),
                   ('Op_Type', 'surgery_type'), ('Pathology', 'histopathology')]


def _modality_rows(patient_rows):
    ep = [r for r in patient_rows if r['cohort'] == 'epilepsy']
    specifications = [(name, name + '_available') for _, name in CLINICAL_FIELDS] + [
        ('exact_epilepsy_duration', 'epilepsy_duration_exact_available'), ('explicit_mri_lesion_status', 'explicit_mri_lesion_status_available'),
        ('structural_connectome_any', 'has_connectome_any_family'), ('valid_primary_connectome', 'has_valid_primary_connectome'),
        ('compatible_roi_mapping', 'has_compatible_ordered_roi_labels'), ('regional_resection', 'has_regional_resection_percentages'),
        ('complete_positive_resection', 'complete_positive_resection_both_interpretations'), ('resection_mask', 'has_resection_mask_file'),
        ('preoperative_T1', 'has_preoperative_t1_file'), ('matching_atlas_volume', 'has_matching_parcellation_map'),
        ('paired_anatomical_inputs', 'has_matching_anatomical_pair'), ('reviewed_anatomical_overlay', 'anatomical_overlay_reviewed'),
        ('year1_followup_availability_only', 'has_year1_followup_availability_only'), ('year2_followup_availability_only', 'has_year2_followup_availability_only')]
    result = []
    for name, field in specifications:
        values = [r.get(field) for r in ep]
        endpoint = 'followup' in name
        count = values.count(True)
        documented_missing = values.count(False) if endpoint else 0
        result.append({'variable': name, 'manifest_field': field, 'available_count': count,
                       'documented_missing_count': documented_missing, 'unknown_count': len(ep)-count-documented_missing,
                       'denominator': len(ep), 'source': 'participant crosswalk; documented NA endpoint flags only' if endpoint else 'participant crosswalk'})
    return result


def _cohort_flow(patient_rows, cohorts, thresholds):
    ep = [r for r in patient_rows if r['cohort'] == 'epilepsy']
    count = lambda field: sum(r.get(field) is True for r in ep)
    stages = {'A_total_unique_epilepsy_patients': len(ep), 'B_healthy_controls': sum(r['cohort'] == 'healthy_control' for r in patient_rows),
              'C_patients_with_structural_connectomes': count('has_connectome_any_family'),
              'D_patients_with_any_valid_connectivity_matrix': count('has_any_valid_connectivity_matrix'),
              'E_patients_with_compatible_roi_labels': count('has_any_compatible_roi_labels'),
              'F_patients_with_regional_resection_fractions': count('has_regional_resection_percentages'),
              'G_patients_with_resection_masks': count('has_resection_mask_file'),
              'H_patients_with_year1_followup_availability_only': count('has_year1_followup_availability_only'),
              'I_patients_with_year2_followup_availability_only': count('has_year2_followup_availability_only'),
              'J_valid_network_roi_resection_year1_intersection': len(cohorts['A_candidate_structural_resection_year1']),
              'K_all_anatomical_qc_inputs_present': sum(all(r.get(field) is True for field in ('has_valid_primary_connectome','has_compatible_ordered_roi_labels','has_resection_mask_file','has_matching_anatomical_pair','mask_spatial_metadata_valid')) for r in ep),
              'L_anatomical_qc_passed': count('anatomical_overlay_reviewed')}
    flow = [{'flow_type': 'availability', 'stage': stage, 'count': count, 'denominator': len(ep) if not stage.startswith('B_') else count,
             'criterion': 'Independent availability; E is lexical; J and K are candidate intersections'} for stage, count in stages.items()]
    for name, group in cohorts.items():
        flow.append({'flow_type': 'cumulative', 'stage': name, 'count': len(group), 'denominator': len(ep),
            'criterion': 'Nested candidate intersection; unit and anatomical equivalence remain unresolved'})
    return flow + thresholds, stages


def _source_provenance():
    root = Path(__file__).resolve().parents[3]
    try:
        revision = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=root, text=True).strip()
        dirty = bool(subprocess.check_output(['git', 'status', '--porcelain'], cwd=root, text=True).strip())
    except (OSError, subprocess.CalledProcessError):
        revision, dirty = None, None
    return {'git_revision': revision, 'working_tree_dirty': dirty,
            'source_hashes': {p.relative_to(root).as_posix(): sha256_file(p) for p in sorted((root/'src/dtdre').rglob('*.py'))},
            'python': platform.python_version(), 'platform': platform.platform(),
            'numpy': np.__version__}


def run_m11_audit(data_root: Path, output_root: Path | None = None, *, workers: int = 1) -> dict[str, Any]:
    """Execute the local, outcome-blinded audit and verify all generated deliverables."""
    from dtdre.ingest.ideas_m11_reporting import create_figures, write_reports, verify_artifacts
    import pyarrow as pa
    import pyarrow.parquet as pq
    import importlib.metadata

    start = time.monotonic()
    data_root = data_root.expanduser().resolve()
    output_root = (output_root or data_root/'derived/M1.1').expanduser().resolve()
    repo = Path(__file__).resolve().parents[3]
    if not data_root.is_dir():
        raise FileNotFoundError('Data root does not exist')
    if (output_root == repo or repo in output_root.parents or output_root == data_root or output_root in data_root.parents
            or (data_root in output_root.parents and 'derived' not in output_root.relative_to(data_root).parts)):
        raise ValueError('Participant-level audit output must be a separate directory outside the Git repository')
    if workers < 1:
        raise ValueError('workers must be positive')
    free_before = shutil.disk_usage(data_root).free
    if free_before < 1024**3:
        raise OSError('Insufficient disk space for audit outputs')
    sources = _source_paths(data_root)
    output_root.mkdir(parents=True, exist_ok=True)
    print('M1.1 verifying source archives and extracted contents', flush=True)
    network_root, mask_root, archive_rows, missing = _extract_release(sources, output_root)
    inventory_rows, inventory = _dataset_inventory(sources, archive_rows, data_root)
    _write_csv(output_root/'dataset_inventory.csv', inventory_rows, ['path','filename','format','compressed_bytes','uncompressed_bytes','sha256','file_count','archive_integrity','documentation_available'])
    _write_csv(output_root/'archive_checksums.csv', archive_rows, None if archive_rows else ['archive','scope','compressed_bytes','uncompressed_bytes','sha256','integrity','file_count'])
    source = lambda name: _find_source(sources, name)
    for name in ('Metadata_Release_Anon.csv','Metadata_Controls_Release.csv','IDEAS_regionNames.xlsx','table_resected.csv','readme_metadata.pdf'):
        if source(name) is None:
            missing.append(name)
    metadata_path = source('Metadata_Release_Anon.csv')
    headers, metadata, epids, ep_stats = _clinical_records(metadata_path)
    _, controls, controlids, hc_stats = _clinical_records(source('Metadata_Controls_Release.csv'))
    endpoint_flags, endpoints = restricted_outcome_availability(metadata_path) if metadata_path else ({}, {'fields': {}, 'outcome_values_returned_or_logged': False})
    labels = _load_region_labels(source('IDEAS_regionNames.xlsx')) if source('IDEAS_regionNames.xlsx') else {}
    regions, regional_values, regional_stats = _table_resection(source('table_resected.csv')) if source('table_resected.csv') else ([], {}, {'region_rows': 0, 'missing_cells': 0})
    matrix_rows, primary_matrices, unparsed = _audit_matrices(network_root, labels, workers)
    crosswalk, roi_summaries = _roi_crosswalk(labels, regions, matrix_rows)
    _write_csv(output_root/'roi_crosswalk.csv', crosswalk, None if crosswalk else ['crosswalk_version','atlas_id','original_connectivity_label','original_resection_label','canonical_roi_label','hemisphere','validation_status'])
    print('M1.1 auditing resection mask headers and participant linkage', flush=True)
    mask_rows, mask_index = _mask_inventory(mask_root)
    anatomy = _anatomical_inputs(data_root)
    source_ids = {'epilepsy_metadata': epids, 'healthy_controls': controlids,
                  'networks': {r['participant_id'] for r in matrix_rows if r.get('participant_id')},
                  'regional_resection': set(regional_values), 'masks': mask_index['mask_ids'],
                  'anatomy': set(anatomy['t1']) | set(anatomy['parcellation']) | set(anatomy['freesurfer'])}
    mappings, id_audit = _id_map(source_ids)
    epi_keys = set(mappings['epilepsy_metadata'].values())
    control_keys = set(mappings['healthy_controls'].values())
    groups = _network_groups(matrix_rows, mappings, epi_keys, control_keys)
    content_counts = Counter(r['sha256'] for r in matrix_rows if r.get('sha256'))
    for row in matrix_rows:
        if row.get('sha256'):
            row['identical_matrix_file_count'] = content_counts[row['sha256']]
    _write_csv(output_root/'connectivity_qc.csv', matrix_rows, None if matrix_rows else ['participant_id','tractography_family','atlas_id','measure','matrix_rows','matrix_columns','qc_status','hard_failures'])
    _write_csv(output_root/'atlas_compatibility.csv', roi_summaries + groups, None if roi_summaries or groups else ['summary_row','tractography_family','atlas_id','measure','status'])
    resection_rows, region_summary, resection_summary, distributions, thresholds, resection_stats = _resection_analysis(regions, regional_values, mappings, epi_keys)
    _write_csv(output_root/'resection_qc.csv', resection_rows + [dict(row_type='mask_qc', **row) for row in mask_rows],
               None if resection_rows or mask_rows else ['row_type','participant_id','region','original_resection_value','units_status'])
    patient_rows = _participant_rows(mappings, metadata, controls, endpoint_flags, matrix_rows, mask_rows, anatomy,
                                     resection_summary, roi_summaries, ep_stats, hc_stats)
    cohorts = _cohort_sets(patient_rows)
    independent = _independent_cohort_counts(patient_rows)
    cohort_counts = {stage: len(items) for stage, items in cohorts.items()}
    if independent != cohort_counts:
        raise RuntimeError('Independent cohort cross-check failed')
    from dtdre.ingest.ideas_m11_independent import check_candidate_cohorts
    raw_check = check_candidate_cohorts(metadata_path, source('IDEAS_regionNames.xlsx'), source('table_resected.csv'),
        network_root, mask_root, endpoint_flags, ambiguous=bool(id_audit['ambiguous_numeric_id_groups'] or
        ep_stats.get('conflicting_duplicate_ids') or hc_stats.get('conflicting_duplicate_ids') or (epi_keys & control_keys) or
        regional_stats.get('duplicate_participant_columns') or regional_stats.get('duplicate_region_names')))
    if raw_check['status'] == 'PASS' and any(cohort_counts[k] != v for k,v in raw_check['counts'].items()):
        raise RuntimeError('Independent source-level candidate cohort cross-check failed')
    for row in patient_rows:
        for name, group in cohorts.items():
            row[name] = row['participant_key'] in group
        row['eligibility_pending_scientific_review'] = row['A_candidate_structural_resection_year1'] and not row['D_plus_reviewed_anatomical_alignment']
    manifest_path = output_root/'patient_manifest.parquet'
    temp_manifest = output_root/'.patient_manifest.parquet.partial'
    table = pa.Table.from_pylist(patient_rows) if patient_rows else pa.table({
        'participant_id': pa.array([],type=pa.string()), 'participant_key': pa.array([],type=pa.string()),
        'cohort': pa.array([],type=pa.string()), **{k:pa.array([],type=pa.bool_()) for k in cohorts}})
    pq.write_table(table, temp_manifest, compression='zstd')
    temp_manifest.chmod(0o600)
    temp_manifest.replace(manifest_path)
    availability = _modality_rows(patient_rows)
    _write_csv(output_root/'modality_availability.csv', availability)
    flow, stages = _cohort_flow(patient_rows, cohorts, thresholds)
    _write_csv(output_root/'cohort_flow.csv', flow)
    exclusions = Counter()
    for row in patient_rows:
        if row['cohort'] != 'epilepsy':
            if row['cohort'] == 'unmatched':
                exclusions['unmatched_external_participant'] += 1
            continue
        for field, reason in [('identity_resolved','identity_unresolved'), ('has_valid_primary_connectome','primary_network_missing_or_invalid'),
                ('has_compatible_ordered_roi_labels','compatible_primary_roi_missing'), ('complete_positive_resection_both_interpretations','complete_positive_resection_unavailable'),
                ('has_year1_followup_availability_only','year1_followup_unavailable_or_unknown'), ('has_resection_mask_file','matched_mask_absent'),
                ('has_matching_anatomical_pair','matched_T1_and_parcellation_absent'), ('anatomical_overlay_reviewed','independent_overlay_pending')]:
            if row[field] is not True:
                exclusions[reason] += 1
    _write_csv(output_root/'exclusion_summary.csv', [{'reason': reason,'count': count} for reason,count in sorted(exclusions.items())], ['reason','count'])
    # Statistics and figures exclude duplicate matrix sessions as repeated independent observations.
    grouped_primary = defaultdict(list)
    for row, matrix in primary_matrices:
        if row.get('participant_key') in epi_keys and row['qc_status']=='PASS':
            grouped_primary[(row['tractography_family'], row['participant_key'])].append(matrix)
    means, strengths, density = defaultdict(list), defaultdict(list), defaultdict(list)
    for (family, _), matrices in grouped_primary.items():
        if len(matrices) == 1:
            matrix = matrices[0]
            means[family].append(matrix)
            strengths[family].extend(matrix.sum(axis=1).tolist())
            density[family].append(float(np.count_nonzero(np.triu(matrix,1)>0)/(matrix.shape[0]*(matrix.shape[0]-1)/2)))
    means = {family: np.mean(matrices, axis=0) for family, matrices in means.items()}
    figures = create_figures(output_root/'figures', flow, availability, groups, region_summary, distributions, roi_summaries, means, strengths, density, patient_rows)
    mask_keys, regional_keys = set(mappings['masks'].values()), set(mappings['regional_resection'].values())
    id_audit.update({'unmatched_masks': len(mask_keys - epi_keys - control_keys), 'unmatched_resection_ids': len(regional_keys-epi_keys-control_keys),
                    'unmatched_network_ids': len(set(mappings['networks'].values())-epi_keys-control_keys),
                    'epilepsy_control_id_overlap': len(epi_keys & control_keys), 'matched_masks_and_any_resection': sum(r['cohort']=='epilepsy' and r['has_resection_mask_file'] and r['has_regional_resection_percentages'] for r in patient_rows),
                    'network_mask_session_number_mismatches': sum(r['network_mask_session_number_agrees'] is False for r in patient_rows)})
    primary_summary = next((row for row in roi_summaries if row['tractography_family']==PRIMARY_FAMILY and row['atlas_id']==PRIMARY_ATLAS), {})
    invalid = [r for r in matrix_rows if r['qc_status']=='FAIL']
    resource_scale = 1 if platform.system()=='Darwin' else 1024
    provenance = _source_provenance()
    provenance.update({'runtime_seconds': time.monotonic()-start, 'peak_parent_rss_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*resource_scale,
                       'peak_child_rss_bytes': resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss*resource_scale,
                       'package_versions': {name: importlib.metadata.version(name) for name in ('numpy','matplotlib','openpyxl','pyarrow')},
                       'configuration': {'workers': workers, 'primary_family': PRIMARY_FAMILY, 'primary_atlas': PRIMARY_ATLAS,
                                         'primary_measure': PRIMARY_MEASURE, 'thresholds':[.25,.50,.75], 'units_status':'UNRESOLVED',
                                         'symmetry_rule':'exact symmetry, zero diagonal, finite nonnegative, nonzero, expected atlas dimensions'}})
    qc = {'schema_version':'2.0','audit_timestamp_utc':datetime.now(timezone.utc).isoformat(),'data_root':str(data_root),
          'patient_level_outputs_directory':str(output_root),'source_inventory':inventory,'missing_source_files':missing,
          'archive_integrity':{'all_archives_crc_pass':bool(archive_rows) and all(r['integrity']=='PASS' for r in archive_rows),'archive_count':len(archive_rows)},
          'extraction':{'network_csv_files':len(matrix_rows),'unparsed_network_files':unparsed,'mask_files':len(mask_rows),'free_disk_bytes_before':free_before,'free_disk_bytes_after':shutil.disk_usage(output_root).free},
          'connectivity_qc':{'valid_matrices':len(matrix_rows)-len(invalid),'invalid_matrices':len(invalid),
                             'matrices_with_descriptive_warnings':sum(r['qc_status']=='PASS' and bool(r.get('descriptive_warnings')) for r in matrix_rows),
                             'hard_failure_counts':dict(Counter(reason for r in invalid for reason in r['hard_failures'].split(';') if reason)),
                             'group_count':len(groups),
                             'identical_matrix_content_groups':sum(count>1 for count in content_counts.values()),
                             'files_in_identical_content_groups':sum(count for count in content_counts.values() if count>1),
                             'invalid_unique_participants':len({r.get('participant_key') for r in invalid if r.get('participant_key')}),
                             'invalid_measures':dict(Counter(r.get('measure','unknown') for r in invalid)),
                             'matrix_anomaly_counts':{field:sum(bool(r.get(field)) for r in matrix_rows) for field in ('missing_values','nonfinite_cells','negative_weights','all_zero','diagonal_nonzero_count','blank_cells','malformed_cells','isolated_nodes')},
                             'asymmetric_matrix_count':sum(r.get('exactly_symmetric') is False for r in matrix_rows),
                             'primary_patient_density':{k:_percentiles(v,'density') for k,v in density.items()}},
          'cohort_availability':stages,'cumulative_flow':cohort_counts,'independent_cohort_crosscheck':{'counts':independent,'status':'PASS','source_level_check':raw_check},
          'identity_reconciliation':id_audit,'clinical_metadata':{'epilepsy':{k:v for k,v in ep_stats.items() if k not in ('conflict_ids','row_counts')},
                                                                 'controls':{k:v for k,v in hc_stats.items() if k not in ('conflict_ids','row_counts')},
                                                                 'header_fields':headers,'explicit_mri_lesion_status_available':False},
          'clinical_outcomes':endpoints,'regional_resection_table':regional_stats | resection_stats,
          'resection_units':{'status':'UNRESOLVED','interpretations':['fraction','percent'],'primary_interpretation':None,'threshold_sensitivity':thresholds},
          'roi_compatibility':{'atlas_summaries':roi_summaries,'primary_crosswalk':primary_summary,'anatomical_equivalence':'PENDING'},
          'mask_qc':{'mask_file_count':len(mask_rows),'unique_mask_participant_count':len(mask_index['mask_ids']),
                     'valid_header_count':sum(not r.get('header_error') for r in mask_rows),'nonempty_mask_count':sum((r.get('nonzero_voxel_count') or 0)>0 for r in mask_rows),
                     'spatial_metadata_valid_count':sum(r.get('spatial_metadata_valid') is True for r in mask_rows),
                     'preoperative_t1_files_found':sum(len(v) for v in anatomy['t1'].values()),'matching_parcellation_volume_files_found':sum(len(v) for v in anatomy['parcellation'].values()),
                     'anatomical_overlay_verified':False},
          'primary_network_recommendation':{'family':PRIMARY_FAMILY,'atlas':PRIMARY_ATLAS,'measure':PRIMARY_MEASURE,
                                            'valid_patient_count':sum(r['cohort']=='epilepsy' and r['has_valid_primary_connectome'] for r in patient_rows),
                                            'recommendation_status':'CANDIDATE; anatomical equivalence and measurement units pending'},
          'outcomes_blinded':True,'no_simulations_or_patient_selection':True,'figures':figures,'provenance':provenance,
          'scientific_readiness':'PENDING','software_execution_status':'PASS','source_availability_status':'PENDING' if missing else 'PASS'}
    _atomic_json(output_root/'qc_summary.json', qc)
    write_reports(output_root, qc, availability, groups, flow, inventory_rows, archive_rows)
    verification = verify_artifacts(output_root, qc)
    qc['artifact_verification'] = verification
    qc['provenance']['total_runtime_seconds'] = time.monotonic()-start
    qc['provenance']['peak_parent_rss_bytes'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*resource_scale
    if verification['status'] != 'PASS':
        qc['software_execution_status'] = 'FAIL'
    _atomic_json(output_root/'qc_summary.json', qc)
    if verification['status'] != 'PASS':
        raise RuntimeError('Audit artifact verification failed')
    print(f"M1.1 QC complete: {len(matrix_rows):,} matrices, {len(figures)} figure files; scientific readiness pending", flush=True)
    return qc
