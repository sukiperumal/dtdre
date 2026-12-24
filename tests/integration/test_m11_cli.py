from __future__ import annotations

from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pytest
from openpyxl import Workbook

from dtdre.cli.main import main
from dtdre.ingest.ideas_m11 import run_m11_audit


@pytest.fixture
def local_release(tmp_path):
    root = tmp_path / 'release'
    root.mkdir()
    labels = [f'l.region{i}' for i in range(41)] + [f'r.region{i}' for i in range(41)]
    mapped = ['ctx-lh-' + name[2:] if name.startswith('l.') else 'ctx-rh-' + name[2:] for name in labels]
    array = np.ones((82, 82)) - np.eye(82)
    nested = BytesIO()
    with ZipFile(nested, 'w') as archive:
        for participant in ('alpha', 'control'):
            path = f'probabilistic_tractography/Lausanne-36/sub-{participant}/ses-1/dwi/sub-{participant}_ses-1_fixture_CountScaled.csv'
            archive.writestr(path, '\n'.join(','.join(map(str, row)) for row in array))
    with ZipFile(root / 'networks.zip', 'w') as archive:
        archive.writestr('probabilistic_tractography.zip', nested.getvalue())
    with ZipFile(root / 'masks.zip', 'w'):
        pass
    (root / 'Metadata_Release_Anon.csv').write_text('ID,Sex,ILAE_Year1,ILAE_Year2\nalpha,F,synthetic_endpoint,NA\nbeta,M,NA,NA\n')
    (root / 'Metadata_Controls_Release.csv').write_text('ID,Sex\ncontrol,M\n')
    (root / 'table_resected.csv').write_text('Region,alpha,beta\n' + '\n'.join(f'{name},{0.8 if i==0 else 0},NA' for i, name in enumerate(mapped)))
    workbook = Workbook()
    sheet = workbook.active
    sheet.title = 'scale36'
    for label in labels:
        sheet.append([label])
    workbook.save(root / 'IDEAS_regionNames.xlsx')
    return root


def test_run_m11_creates_complete_reports(local_release):
    qc = run_m11_audit(local_release)
    output = local_release / 'derived' / 'M1.1'
    assert (output / 'modality_availability.csv').is_file()
    assert (output / 'M1.1_findings.md').is_file()
    assert qc['cohort_availability']['D_patients_with_any_valid_connectivity_matrix'] == 1
    report = (output / 'M1.1_findings.md').read_text()
    assert '2 matrices passed hard numerical QC' in report
    assert 'D_patients_with_any_valid_connectivity_matrix' in report
    assert 'synthetic_endpoint' not in report
    assert qc['artifact_verification']['status'] == 'PASS'
    assert qc['cumulative_flow']['A_candidate_structural_resection_year1'] == 1
    assert qc['cumulative_flow']['B_plus_matched_mask'] == 0
    assert qc['roi_compatibility']['primary_crosswalk']['matched_roi_count'] == 82
    from dtdre.ingest.ideas_m11_reporting import REQUIRED_FILES, FIGURE_STEMS
    assert all((output / name).stat().st_size > 0 for name in REQUIRED_FILES)
    assert len(list((output/'figures').glob('*.png'))) == len(FIGURE_STEMS) == 10
    assert len(list((output/'figures').glob('*.pdf'))) == 10
    assert qc['artifact_verification']['files_verified'] == 33
    import pyarrow.parquet as pq
    manifest=pq.read_table(output/'patient_manifest.parquet')
    assert 'synthetic_endpoint' not in str(manifest.to_pylist())


def test_audit_cli_registered(local_release):
    assert main(['audit-m11', '--data-root', str(local_release)]) == 0


def test_missing_sources_continue_independent_audit(tmp_path):
    root=tmp_path/'partial-release';root.mkdir()
    (root/'Metadata_Release_Anon.csv').write_text('ID,Sex,ILAE_Year1\nalpha,F,NA\n')
    qc=run_m11_audit(root)
    assert qc['source_availability_status']=='PENDING'
    assert qc['artifact_verification']['status']=='PASS'
    assert qc['cohort_availability']['A_total_unique_epilepsy_patients']==1
    assert qc['cohort_availability']['C_patients_with_structural_connectomes']==0
    assert qc['cumulative_flow']['A_candidate_structural_resection_year1']==0
