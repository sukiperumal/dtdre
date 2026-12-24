from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from dtdre.ingest import ideas_m11 as audit


def test_atlas_parsing_uses_directory_and_filename(tmp_path):
    matrix = tmp_path / 'probabilistic_tractography' / 'probabilistic_tractography' / 'Lausanne-36-Dilated' / 'sub-fixture' / 'ses-1' / 'dwi' / 'sub-fixture_ses-1_example_CountScaled.csv'
    matrix.parent.mkdir(parents=True)
    matrix.write_text('0,1\n1,0\n')
    paths = list(audit._network_paths(tmp_path))
    assert len(paths) == 1
    assert paths[0][1:] == ('probabilistic_tractography', 'Lausanne-36-Dilated', 'fixture', 1, 'CountScaled')


def test_all_zero_matrix_is_rejected(tmp_path):
    path = tmp_path / 'zero.csv'
    np.savetxt(path, np.zeros((2, 2)), delimiter=',')
    row, _ = audit._matrix_qc(path, 'synthetic', 'synthetic', 'fixture', 1, 'CountScaled')
    assert not row['qc_valid_finite_square_nonnegative']


def test_anatomical_availability_per_participant(tmp_path):
    files = ['sub-alpha/ses-1/anat/sub-alpha_ses-1_T1w.nii.gz',
             'sub-beta/ses-1/anat/sub-beta_ses-1_atlas-Lausanne36_dseg.nii.gz',
             'sub-gamma/ses-2/anat/sub-gamma_ses-2_T1w.nii.gz',
             'sub-gamma/ses-1/anat/sub-gamma_ses-1_atlas-Lausanne36_dseg.nii.gz']
    for name in files:
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    anatomy = audit._anatomical_inputs(tmp_path)
    assert set(anatomy['t1']) == {'alpha', 'gamma'}
    assert set(anatomy['parcellation']) == {'beta', 'gamma'}
    assert not anatomy['paired']




@pytest.mark.parametrize(('array','reason'), [
    ([[0,1],[0,0]], 'asymmetric'),
    ([[1,1],[1,0]], 'nonzero_diagonal'),
    ([[0,-1],[-1,0]], 'negative_weights'),
    ([[0,np.nan],[np.nan,0]], 'nonfinite_values'),
    ([[0,1,2],[1,0,2]], 'not_nonempty_square'),
])
def test_invalid_matrix_hard_failures(tmp_path, array, reason):
    path = tmp_path / 'matrix.csv'
    np.savetxt(path, array, delimiter=',')
    row, _ = audit._matrix_qc(path, 'synthetic', 'synthetic', 'fixture', 1, 'Count')
    assert row['qc_status'] == 'FAIL'
    assert reason in row['hard_failures']


def test_dimension_failure_and_disconnected_warning(tmp_path):
    path = tmp_path / 'matrix.csv'
    np.savetxt(path, [[0,1,0],[1,0,0],[0,0,0]], delimiter=',')
    row, _ = audit._matrix_qc(path,'synthetic','synthetic','fixture',1,'Count',expected_dimension=3)
    assert row['qc_status'] == 'PASS'
    assert row['isolated_nodes'] == 1
    assert row['connected_components_union_positive_edges'] == 2
    assert 'disconnected_components' in row['descriptive_warnings']
    row, _ = audit._matrix_qc(path,'synthetic','synthetic','fixture',1,'Count',expected_dimension=4)
    assert 'wrong_atlas_dimension' in row['hard_failures']


def test_resection_conversions_preserve_unknown_and_zero():
    assert audit._fractions(.8) == (.8,.008)
    assert audit._fractions(0) == (0,0)
    assert audit._fractions(None) == (None,None)
    assert audit._fractions(80) == (None,.8)
    assert audit._fractions(101) == (None,None)


def test_roi_translation_hemisphere_and_reordering():
    labels = ['Left-Hippocampus','l.bankssts','r.bankssts']
    regions = ['ctx-rh-bankssts','ctx-lh-bankssts','Left-Hippocampus']
    rows = [{'tractography_family':'probabilistic_tractography','atlas_id':'Lausanne-36','matrix_rows':3,'matrix_columns':3}]
    crosswalk, summary = audit._roi_crosswalk({'scale36':labels}, regions, rows)
    assert [row['mapped_matrix_index'] for row in crosswalk] == [2,1,0]
    assert [row['hemisphere'] for row in crosswalk] == ['left','left','right']
    assert [row['tissue_class'] for row in crosswalk] == ['subcortical','cortical','cortical']
    assert summary[0]['matched_roi_count'] == 3
    assert all('ANATOMY_PENDING' in row['validation_status'] for row in crosswalk)
    _, summary = audit._roi_crosswalk({'scale36':labels}, regions+['ctx-lh-bankssts'], rows)
    assert not summary[0]['full_lexical_mapping']


def test_metadata_duplicates_and_colliding_ids(tmp_path):
    path=tmp_path/'clinical.csv'
    path.write_text('ID,Sex,ILAE_Year1\n01,F,secret1\n01,F,secret2\n02,M,secret1\n02,F,secret2\n')
    _, records, ids, stats=audit._clinical_records(path)
    assert len(ids)==2 and stats['duplicate_rows']==2 and stats['conflicting_duplicate_ids']==1
    assert set(records)=={'01'} and 'ILAE_Year1' not in records['01']
    mappings, info=audit._id_map({'clinical':{'01','1'},'mask':{'1'}})
    assert info['ambiguous_numeric_id_groups']==1
    assert mappings['clinical']['01'].startswith('ambiguous:')
    mappings, info=audit._id_map({'clinical':{'01'},'mask':{'1'}})
    assert not info['ambiguous_numeric_id_groups']
    assert mappings['clinical']['01']==mappings['mask']['1']


def test_endpoint_availability_only_duplicate_conflicts_and_label_invariance(tmp_path):
    path=tmp_path/'clinical.csv'
    path.write_text('ID,ILAE_Year1,ILAE_Year2\nalpha,secretA,NA\nalpha,secretB,NA\nbeta,secretC,\nbeta,NA,\n')
    flags, summary=audit.restricted_outcome_availability(path)
    assert flags['alpha']['ILAE_Year1'] is True and flags['alpha']['ILAE_Year2'] is False
    assert flags['beta']['ILAE_Year1'] is None and flags['beta']['ILAE_Year2'] is None
    assert summary['fields']['ILAE_Year1']=={'recorded':1,'duplicate_availability_conflict':1}
    assert 'secret' not in repr((flags,summary))
    path.write_text(path.read_text().replace('secretA','otherA').replace('secretB','otherB').replace('secretC','otherC'))
    assert audit.restricted_outcome_availability(path)==(flags,summary)


def test_cohort_intersection_is_nested_and_outcome_availability_only():
    shared={'cohort':'epilepsy','identity_resolved':True,'has_valid_primary_connectome':True,
            'has_compatible_ordered_roi_labels':True,'complete_positive_resection_both_interpretations':True,
            'has_year1_followup_availability_only':True,'has_resection_mask_file':True,
            'has_matching_anatomical_pair':True,'mask_spatial_metadata_valid':True,'anatomical_overlay_reviewed':False}
    rows=[dict(shared,participant_key='a'),dict(shared,participant_key='b',has_resection_mask_file=False),
          dict(shared,participant_key='c',has_year1_followup_availability_only=None),
          dict(shared,participant_key='d',identity_resolved=False)]
    cohorts=audit._cohort_sets(rows)
    assert list(map(len,cohorts.values()))==[2,1,1,0]
    assert {k:len(v) for k,v in cohorts.items()}==audit._independent_cohort_counts(rows)


def test_anatomical_pair_requires_same_participant_and_session(tmp_path):
    for filename in ['sub-abc/ses-1/anat/sub-abc_ses-1_T1w.nii.gz',
                     'sub-abc/ses-1/anat/sub-abc_ses-1_atlas-Lausanne36_dseg.nii.gz',
                     'sub-xyz/ses-1/anat/sub-xyz_ses-1_FLAIR.nii.gz']:
        p=tmp_path/filename;p.parent.mkdir(parents=True,exist_ok=True);p.touch()
    anatomy=audit._anatomical_inputs(tmp_path)
    assert set(anatomy['paired'])=={'abc'}
    assert 'xyz' not in anatomy['t1']


def test_zip_traversal_rejected(tmp_path):
    from zipfile import ZipFile
    path=tmp_path/'bad.zip'
    with ZipFile(path,'w') as z:z.writestr('../escape.txt','bad')
    with pytest.raises(ValueError,match='unsafe'):
        audit.safe_extract_zip(path,tmp_path/'extracted',max_uncompressed_bytes=100)
    assert not (tmp_path/'escape.txt').exists()


def test_missing_resection_nan_is_unknown_not_malformed(tmp_path):
    path=tmp_path/'table.csv';path.write_text('region,alpha,beta\nl.region,NaN,0\nr.region,broken,0.5\n')
    _,values,summary=audit._table_resection(path)
    assert values['alpha']=={'l.region':None,'r.region':None}
    assert summary['missing_cells']==2 and summary['nan_cells']==1 and summary['malformed_cells']==1
    assert values['beta']['l.region']==0


def test_matrix_blank_and_comment_rows_not_silently_skipped(tmp_path):
    path=tmp_path/'matrix.csv'
    for data in ('0,1\n\n1,0\n','0,1\n#wrong\n1,0\n'):
        path.write_text(data)
        row,_=audit._matrix_qc(path,'synthetic','synthetic','fixture',1,'Count')
        assert row['qc_status']=='FAIL'
