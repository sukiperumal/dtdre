"""Aggregate figures, findings and artifact verification for the IDEAS M1.1 audit."""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import numpy as np

REQUIRED_FILES = (
    'dataset_inventory.csv', 'archive_checksums.csv', 'connectivity_qc.csv', 'roi_crosswalk.csv',
    'atlas_compatibility.csv', 'resection_qc.csv', 'modality_availability.csv', 'patient_manifest.parquet',
    'cohort_flow.csv', 'exclusion_summary.csv', 'qc_summary.json', 'M1.1_findings.md', 'M1.1_reproducibility.md',
)
FIGURE_STEMS = ('01_cohort_flow', '02_modality_availability', '03_atlas_network_availability',
                '04_representative_connectivity_heatmaps', '05_network_density_distributions',
                '06_node_strength_distributions', '07_regional_resection_frequency',
                '08_resection_fraction_distributions', '09_resection_threshold_sensitivity',
                '10_roi_compatibility_summary')
SOURCE_EVIDENCE = '''### Release evidence and anatomical requirements

The [IDEAS II paper](https://doi.org/10.1002/epi.70186), sections 2.6 and 3.5, describes 216 patients and 98 controls with raw diffusion scans, and a processed-network release of 191 patients and 97 controls. It describes deterministic and iFOD2 probabilistic tracking, SIFT2 filtering, four Lausanne scales with undilated and 1 mm dilated variants, and five edge measures. CountScaled normalizes streamline counts using inverse streamline length and the volumes of the two nodes. Count is a streamline-count measure, MeanFA and MeanMD describe diffusion properties, and MeanLength is a distance measure. For the structural experiments, undilated Lausanne-36 CountScaled is a scientifically plausible candidate, with deterministic CountScaled and raw Count as comparators. Freeze weight normalization only after review; MeanLength is unsuitable as a direct coupling strength.

The [CNNP provider portal](https://www.cnnp-lab.com/ideas-data) names the resection table as percentage involvement of Desikan–Killiany regions and specifies the ordered labels workbook. The [IDEAS I paper](https://doi.org/10.1111/epi.18192), section 2.8, and [RAMPS author code](https://github.com/cnnp-lab/RAMPS) describe cavity-mask generation in preoperative space. They establish the intended spatial reference, but do not establish the numeric units written into `table_resected.csv`. The local metadata README documents clinical fields and endpoint NA missingness, without defining the regional table encoding. The provider's regional-table share page was inaccessible during this review; no table-generation code or exact numeric convention could be verified. Preserve original values and both conditional interpretations. The lexical cortical translation is `l.<name>` to `ctx-lh-<name>` and `r.<name>` to `ctx-rh-<name>`; subcortical labels match by normalized exact name. Named anatomical region and hemisphere agreement is established by this rule, while spatial equivalence of parcel boundaries requires actual label images.

| Required resource | Official location | Download granularity and size |
|---|---|---|
| Raw preoperative T1w and FLAIR, with JSON and participant/session identity | [OpenNeuro IDEAS I ds005602](https://openneuro.org/datasets/ds005602/versions/1.0.0), [provider raw BIDS archive](https://figshare.com/s/4ec743d20cf1c41ed01d) | OpenNeuro [individual-file downloads](https://docs.openneuro.org/user-guide/) and its [DataLad tree](https://github.com/OpenNeuroDatasets/ds005602) support selective retrieval. Exact archive filename and size were unavailable from the share page. |
| Matching diffusion-session acquisition metadata | [OpenNeuro IDEAS II ds007401](https://openneuro.org/datasets/ds007401/versions/1.0.0), [versioned DataLad tree](https://github.com/OpenNeuroDatasets/ds007401) | Selective subject files are supported by DataLad; no additional scans downloaded. |
| FreeSurfer recon-all surface and volumetric derivatives, orig.mgz/brain.mgz/aparc+aseg.mgz and label LUT/annotation | [Current provider Freesurfer_zip bundle](https://figshare.com/s/b13b8bb41390d3f7a088), [IDEAS I original README](https://github.com/OpenNeuroDatasets/ds005602) | Share page inaccessible; exact filename, size and individual-download support are unverified. The IDEAS I README also links the native FreeSurfer original image [share](https://figshare.com/s/f13391a4161b807ce6b0). |
| Undilated Lausanne-36 subject-specific parcellation volume (provider's scale-36/myparc convention), ordered label/LUT, matching DK regional mask reference | [CNNP processed-data portal](https://www.cnnp-lab.com/ideas-data), [IDEAS II processed networks](https://figshare.com/s/2dbae1fbfe72f7e66e1a) | Confirm that exact subject-specific atlas volumes and transforms are included in the FreeSurfer package, or request them from the provider. The network ZIP contains matrices; the matching parcellation archive filename and size remain unverified. |
| Native T1w mask and any FreeSurfer-space mask, transform chain between raw T1w, FreeSurfer conformed space, atlas labels, DWI and resection reference | [Current mask release](https://figshare.com/s/476b37fd883c14f50324), [IDEAS I mask versions](https://figshare.com/s/31ab43d1829b12ac13e8), [RAMPS methodology](https://doi.org/10.1162/IMAG.a.147) | Local masks.zip is present. Confirm exact native scan/session, label interpolation and transform provenance. Obtain missing transforms and reviewer records from the provider if absent. |

Use the raw T1 and corresponding anatomical label image in the same physical space, or apply documented transforms with nearest-neighbor label interpolation. Verify affine, voxel spacing, surgery side, label coverage and all-plane overlay by independent review. Different atlas resolutions or dilation variants require their own matching volumes; do not reuse DK fractions for split or dilated parcels without validated correspondence. The provider's clinical metadata correction dated 2026-12-03 should be checked against the archived source hash and laterality fields. No additional datasets were downloaded.
'''


def create_figures(directory, flow, availability, groups, region_summary, distributions, roi_summaries, means, strengths, density, patient_rows):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    directory.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
    files = []
    colors = ['#246A88', '#D87C52']
    def save(fig, index):
        for extension in ('png','pdf'):
            name = f'{FIGURE_STEMS[index]}.{extension}'
            temp = directory/f'.{FIGURE_STEMS[index]}.partial.{extension}'
            fig.savefig(temp, format=extension, dpi=300, bbox_inches='tight', facecolor='white')
            temp.chmod(0o600)
            temp.replace(directory/name)
            files.append(name)
        plt.close(fig)
    def empty(ax):
        ax.text(.5,.5,'No eligible observations',ha='center',va='center',transform=ax.transAxes)
    def horizontal(ax, labels, counts, title):
        if labels:
            ax.barh(range(len(labels)),counts,color=colors[0]); ax.set_yticks(range(len(labels)),labels); ax.invert_yaxis()
            for i,count in enumerate(counts): ax.annotate(str(count),(count,i),xytext=(4,0),textcoords='offset points',va='center')
            ax.set_xlim(0,max(1,max(counts))*1.17)
        else: empty(ax)
        ax.set_title(title,weight='bold'); ax.set_xlabel('Distinct participants')
    cumulative = [r for r in flow if r['flow_type']=='cumulative']
    fig,ax=plt.subplots(figsize=(8,6),layout='constrained')
    ax.set_xlim(0,1); ax.set_ylim(0,1); ax.axis('off')
    labels=['A · Valid network, mapped ROI, complete positive resection\nand 12-month follow-up availability',
            'B · Matched resection mask','C · Matching T1 and atlas volume','D · Independently reviewed alignment']
    for i,(label,row) in enumerate(zip(labels,cumulative)):
        y=.84-i*.22
        ax.text(.43,y,f"{label}\nN = {row['count']}",ha='center',va='center',fontsize=11,
                bbox=dict(boxstyle='round,pad=.65',fc='#e1eff2' if row['count'] else '#f2f3f4',ec=colors[0],lw=1.2))
        if i+1<len(cumulative):
            ax.annotate('',xy=(.43,y-.15),xytext=(.43,y-.08),arrowprops=dict(arrowstyle='->',lw=1.4,color=colors[0]))
            lost=row['count']-cumulative[i+1]['count']
            ax.text(.70,y-.115,f'Excluded at next stage: {lost}',fontsize=9,va='center',color='#555555')
    ax.set_title('Candidate cohort selection',weight='bold',pad=10)
    ax.text(.5,.05,'Measurement units and spatial equivalence remain unresolved',ha='center',fontsize=9,color='#555555')
    save(fig,0)
    ep=[r for r in patient_rows if r['cohort']=='epilepsy']
    mods=[r for r in availability if 'followup' not in r['variable']]
    fig,ax=plt.subplots(figsize=(10,6),layout='constrained')
    if ep and mods:
        array=np.array([[int(row.get(m['manifest_field']) is True) for row in ep] for m in mods])
        ax.pcolormesh(array,cmap=matplotlib.colors.ListedColormap(['#e4e9ec','#246a88']),vmin=0,vmax=1,shading='flat')
        ax.set_yticks(np.arange(len(mods))+.5,[m['variable'].replace('_',' ') for m in mods],fontsize=8); ax.invert_yaxis(); ax.set_xlabel('Coded participants (index only)')
        ax.set_title('Modality and clinical-field availability',weight='bold')
        from matplotlib.patches import Patch
        ax.legend(handles=[Patch(color='#246a88',label='Recorded / available'),Patch(color='#e4e9ec',label='Absent / unknown')],loc='upper center',bbox_to_anchor=(.5,-.12),ncol=2,frameon=False)
    else: empty(ax)
    save(fig,1)
    selected=[r for r in groups if r['measure']=='CountScaled']
    fig,ax=plt.subplots(figsize=(12,5),layout='constrained')
    if selected:
        ax.bar(range(len(selected)),[r['valid_participant_count'] for r in selected],color=[colors[0] if r['tractography_family'].startswith('det') else colors[1] for r in selected]); ax.set_xticks(range(len(selected)),[r['tractography_family'].split('_')[0]+'\n'+r['atlas_id'] for r in selected],rotation=50,ha='right',fontsize=8)
    else: empty(ax)
    ax.set_title('Valid CountScaled matrices by atlas and tractography',weight='bold'); ax.set_ylabel('Distinct participants'); save(fig,2)
    fig,axes=plt.subplots(1,max(1,len(means)),figsize=(5*max(1,len(means)),4.5),layout='constrained',squeeze=False)
    if means:
        positive=np.concatenate([x[x>0] for x in means.values()]); maximum=float(positive.max()); minimum=float(positive.min())
        norm=matplotlib.colors.LogNorm(vmin=minimum, vmax=maximum) if maximum>minimum else matplotlib.colors.Normalize(vmin=0,vmax=maximum)
        cmap=matplotlib.colormaps['viridis'].copy(); cmap.set_bad('#eef1f2')
        for ax,(family,matrix) in zip(axes.flat,sorted(means.items())):
            im=ax.pcolormesh(np.ma.masked_less_equal(matrix,0),cmap=cmap,norm=norm,shading='flat'); ax.invert_yaxis(); ax.set_aspect('equal'); ax.set_title(family.split('_')[0].title()); ax.set_xlabel('ROI index'); ax.set_ylabel('ROI index')
            colorbar = fig.colorbar(im, ax=ax, label='Mean positive weight (log scale)' if maximum > minimum else 'Mean positive weight', shrink=.75)
            # Matplotlib rasterizes long colorbars by default. Keep the full PDF vector.
            if colorbar.solids is not None:
                colorbar.solids.set_rasterized(False)
    else: empty(axes.flat[0])
    fig.suptitle('Lausanne-36 CountScaled mean patient connectomes',weight='bold'); save(fig,3)
    for index,values,xlabel,title in [(4,density,'Positive edge density','Patient network density'),(5,strengths,'Node strength','Node strength within audited patient networks')]:
        fig,ax=plt.subplots(figsize=(8,4.5),layout='constrained')
        for i,(family,vals) in enumerate(sorted(values.items())):
            if vals: ax.hist(vals,bins=32,density=True,alpha=.6,color=colors[i%2],label=family.split('_')[0])
        if values: ax.legend(frameon=False)
        else: empty(ax)
        ax.set_title(title+' · Lausanne-36 CountScaled',weight='bold'); ax.set_xlabel(xlabel); ax.set_ylabel('Distribution density'); save(fig,index)
    top=sorted(region_summary,key=lambda r:r['patients_affected_count'],reverse=True)[:25]
    fig,ax=plt.subplots(figsize=(9,8),layout='constrained'); horizontal(ax,[r['region'] for r in top],[r['patients_affected_count'] for r in top],'Most frequently affected regions (positive original values)'); save(fig,6)
    fig,axes=plt.subplots(1,2,figsize=(10,4),layout='constrained')
    for ax,unit in zip(axes,['fraction','percent']):
        vals=distributions.get(unit,[])
        if vals: ax.hist(vals,bins=32,color=colors[0 if unit=='fraction' else 1])
        else: empty(ax)
        ax.set_title(f'If source stores {unit}s'); ax.set_xlabel('Conditional fraction'); ax.set_ylabel('Positive region-patient cells')
    fig.suptitle('Resection distribution under unresolved measurement units',weight='bold'); save(fig,7)
    fig,ax=plt.subplots(figsize=(8,4.5),layout='constrained'); thresholds=[r for r in flow if r['flow_type']=='threshold_sensitivity']
    width=.35
    for i,unit in enumerate(['fraction','percent']):
        rows=[r for r in thresholds if r['interpretation']==unit]
        if rows and any(r['fallback_proportion'] is not None for r in rows):
            ax.bar(np.arange(len(rows))+(i-.5)*width,[100*(r['fallback_proportion'] or 0) for r in rows],width,color=colors[i],label=f'If source stores {unit}s (n={rows[0]["denominator"]})')
    ax.set_xticks(range(3),['0.25','0.50','0.75']); ax.set_ylabel('Complete positive patients requiring fallback (%)'); ax.set_xlabel('Threshold'); ax.set_title('Resection threshold sensitivity',weight='bold'); ax.set_ylim(0,110)
    if ax.has_data(): ax.legend(frameon=False,loc='upper center',bbox_to_anchor=(.5,-.17),ncol=1)
    else: empty(ax)
    save(fig,8)
    fig,ax=plt.subplots(figsize=(9,5),layout='constrained')
    unique={r['atlas_id']:r for r in roi_summaries}; rows=[unique[k] for k in sorted(unique)]
    if rows:
        matched=[r['matched_roi_count'] for r in rows]; unmatched=[r['unmatched_roi_count'] for r in rows]
        ax.barh(range(len(rows)),matched,color=colors[0],label='Uniquely mapped names'); ax.barh(range(len(rows)),unmatched,left=matched,color='#cbd5de',label='Unmatched connectome names'); ax.set_yticks(range(len(rows)),[r['atlas_id'] for r in rows]); ax.invert_yaxis(); ax.legend(frameon=False)
    else: empty(ax)
    ax.set_xlabel('Atlas regions'); ax.set_title('Lexical ROI compatibility · spatial equivalence pending',weight='bold'); save(fig,9)
    return files


def write_reports(output, qc, availability, groups, flow, inventory, archives):
    counts=qc['cohort_availability']; c=qc['cumulative_flow']; net=qc['connectivity_qc']; roi=qc['roi_compatibility']['primary_crosswalk']; res=qc['regional_resection_table']; mask=qc['mask_qc']; ids=qc['identity_reconciliation']; clinical=qc['clinical_metadata']; p=qc['provenance']; recommendation=qc['primary_network_recommendation']
    lines=['# M1.1 findings — IDEAS I and II', '', 'Outcome-blinded audit of the local processed release. All participant-level artifacts are external.', '', '## Observed cohort flow','', '| Stage | Count |','|---|---:|']
    lines += [f'| {r["stage"]} | {r["count"]} |' for r in flow if r['flow_type'] in {'availability','cumulative'}]
    lines += ['', 'Cohorts A–D are nested candidates. A and B retain unresolved measurement units and anatomical equivalence.', '', '## Clinical and modality availability', '', '| Variable | Available | Documented missing | Unknown / unavailable |', '|---|---:|---:|---:|']
    lines += [f'| {r["variable"]} | {r["available_count"]} | {r["documented_missing_count"]} | {r["unknown_count"]} |' for r in availability]
    lines += ['', '## Threshold sensitivity', '', '| Conditional source interpretation | Threshold | Fallback count | Complete positive denominator | Proportion |','|---|---:|---:|---:|---:|']
    for row in flow:
        if row['flow_type']=='threshold_sensitivity':
            proportion=row['fallback_proportion']; display=f'{proportion:.1%}' if proportion is not None else 'Unknown'
            lines.append(f'| {row["interpretation"]} | {row["threshold"]:.2f} | {row["fallback_count"]} | {row["denominator"]} | {display} |')
    def q(number, title, finding, evidence, interpretation, limitations, status, action):
        lines.extend(['', f'## {number}. {title}', '', f'- **Finding:** {finding}', f'- **Quantitative evidence:** {evidence}', f'- **Interpretation:** {interpretation}', f'- **Limitations:** {limitations}', f'- **Status:** {status}', f'- **Next action:** {action}'])
    q(1,'What data do we actually have?', 'Processed structural matrices, ROI labels, regional resection values, masks and clinical tables.', f'{len(inventory)} source files; {len(archives)} archives; {qc["extraction"]["network_csv_files"]:,} matrices; {mask["mask_file_count"]} masks. Missing inputs: {qc["missing_source_files"]}.', 'Archive integrity and derived file CRCs are checked before QC.', 'Raw anatomical files and spatial references are inventoried separately.', 'PASS' if qc['archive_integrity']['all_archives_crc_pass'] and not qc['missing_source_files'] else 'PENDING', 'Preserve the source hashes and release metadata.')
    q(2,'How many independent patients are available?', f'{counts["A_total_unique_epilepsy_patients"]} epilepsy IDs and {counts["B_healthy_controls"]} control IDs.', f'{counts["C_patients_with_structural_connectomes"]} matched epilepsy patients with matrices; {clinical["epilepsy"].get("duplicate_rows",0)} duplicate clinical rows; {clinical["epilepsy"].get("conflicting_duplicate_ids",0)} conflicting non-endpoint duplicate IDs; {ids["unmatched_masks"]} unmatched mask IDs and {ids["unmatched_resection_ids"]} unmatched regional table IDs.', 'The published processed network count is 191 epilepsy patients and 97 controls; the raw diffusion cohort is 216 and 98 respectively. Linked source IDs are reconciled conservatively.', 'Unmatched data remain in the external manifest; duplicate endpoint classes are never compared.', 'PASS','Resolve unmatched IDs and verify revised metadata with the provider.')
    q(3,'How reliable are the structural connectomes?', f'{net["valid_matrices"]:,} matrices passed hard numerical QC; {net["invalid_matrices"]:,} failed.', f'{net["group_count"]} family–atlas–measure groups, {net["matrices_with_descriptive_warnings"]:,} valid matrices with connectivity warnings. Failure counts: {net["hard_failure_counts"]}; {net['invalid_unique_participants']} distinct participants with failures; failed weighting measures {net['invalid_measures']}; anomaly counts {net['matrix_anomaly_counts']}; asymmetric matrices {net['asymmetric_matrix_count']}.', 'Validity checks include dimension, symmetry, finite nonnegative entries, zero diagonal and nonzero support. Descriptive disconnectedness is retained.', 'Tractography accuracy cannot be verified from matrices alone; counts are matrix files, with distinct participants separately tabulated.', 'PASS' if not net['invalid_matrices'] else 'PENDING','Inspect excluded matrices and use valid candidate matrices only.')
    q(4,'Which atlas and edge weighting should we use?', 'Undilated Lausanne-36 probabilistic CountScaled is the primary candidate.', f'{roi.get("matrix_label_count",0)} ordered labels; {roi.get("exact_untranslated_matches",0)} direct matches; {roi.get("matched_roi_count",0)} unique translated matches. {recommendation["valid_patient_count"]} valid candidate patient networks.', 'Name and hemisphere mapping suggests Desikan–Killiany correspondence; CountScaled reduces streamline count dependence on length and parcel volume.', 'Confirm actual label geometry, atlas version and exact coupling normalization; dilated and finer atlases have different boundaries.', 'PENDING','Review the versioned crosswalk and obtain matched parcellation volumes.')
    q(5,'Can we accurately reconstruct the surgical intervention?', 'Regional values are available, and native-space mask supervision remains pending.', f'{counts["F_patients_with_regional_resection_fractions"]} patients have known regional values; {counts["G_patients_with_resection_masks"]} have matched mask files; {ids["matched_masks_and_any_resection"]} have both. {mask["spatial_metadata_valid_count"]}/{mask["mask_file_count"]} mask headers have finite nonsingular geometry.', 'The source table can support candidate node-removal definitions under explicit unit hypotheses.', 'The numeric convention and actual T1/atlas overlay have not been verified.', 'PENDING','Confirm table units and independently recompute fractions from approved overlays.')
    q(6,'How heterogeneous are the patient networks?', 'Primary-atlas density varies by patient and tracking family.', f'Patient density quantiles by family: {net["primary_patient_density"]}. Per-matrix edge and node-strength distributions are in connectivity_qc.csv.', 'Compare only within a fixed family, atlas and weighting; the family distributions are descriptive.', 'Processed matrices cannot independently establish underlying scan quality or physiological coupling. Identical file-content groups are reported separately from duplicate matrix identity.', 'PASS','Review density, isolated nodes and strength distributions before fixing model settings.')
    q(7,'How heterogeneous are the resections?', f'{res.get("patients_with_multiple_positive_regions",0)} patients have more than one positive regional value.', f'{res.get("patients_complete_positive_both_interpretations",0)} complete positive patients; {res.get("complete_all_zero_patients",0)} complete all-zero patients; {res.get("missing_cells",0)} source-table missing cells, of which {res.get('nan_cells',0)} are explicit NaN; {res.get('malformed_cells',0)} malformed values; raw range {res.get("raw_values_range")}; affected-region quantiles {res.get("affected_region_count")}.', 'Threshold sensitivity is reported for both possible source encodings, conditional on complete positive records.', 'Raw values are preserved; unit encoding has not been validated.', 'PENDING','Obtain the table-generation definition and verify cavity-to-parcel fractions.')
    q(8,'How many patients support retrospective prognosis?', f'{c["A_candidate_structural_resection_year1"]} candidates meet the structural and complete positive resection intersection with 12-month availability.', f'Cohort B {c["B_plus_matched_mask"]}; C {c["C_plus_T1_and_matching_parcellation"]}; D {c["D_plus_reviewed_anatomical_alignment"]}. 12-month availability {counts["H_patients_with_year1_followup_availability_only"]}; 24-month {counts["I_patients_with_year2_followup_availability_only"]}.', 'These are candidate input intersections; the audit only reads endpoint missingness.', 'Outcome evaluation, prediction and clinical validation require later approval and frozen inputs.', 'PENDING','Freeze eligibility after anatomical and unit review.')
    q(9,'Can MRI-negative patients be identified?', 'Explicit specialist-reviewed MRI lesion status is unavailable.', f'{mask["preoperative_t1_files_found"]} local preoperative T1 files; zero explicit MRI-status observations established.', 'MRI-negative classification requires adequate imaging and documented clinical review.', 'Missing lesion annotation cannot establish MRI-negative status.', 'PENDING','Obtain reviewed MRI classification and imaging protocol.')
    q(10,'What additional data are required?', 'Preoperative T1, matching parcellation, FreeSurfer derivatives and transforms, and blinded independent overlays.', f'{mask["preoperative_t1_files_found"]} T1 files and {mask["matching_parcellation_volume_files_found"]} matching atlas volumes found.', 'Resource URLs and acquisition details follow.', 'Exact archive sizes and participant-granular downloads for private Figshare shares could not be verified.', 'PENDING','Acquire only the required matching resources and record release/transform provenance.')
    q(11,'Are we ready for a five-patient pilot?', 'Scientific readiness remains pending.', f'{c["D_plus_reviewed_anatomical_alignment"]} patients passed independent anatomical review; {c["A_candidate_structural_resection_year1"]} structural candidates.', 'Both anatomical equivalence and the measurement convention must be verified before scientific eligibility.', 'No patient selection, simulation or prognosis model was undertaken.', 'PENDING','Complete missing scientific gates before any pilot selection.')
    lines.extend(['',SOURCE_EVIDENCE,'','## Supporting figures','']+[f'- [figures/{name}](figures/{name})' for name in qc['figures']])
    lines.extend(['','All family/atlas/measure details are in atlas_compatibility.csv, per-matrix metrics in connectivity_qc.csv, regional and mask checks in resection_qc.csv, and the external participant manifest contains linked source IDs, availability and candidate eligibility.'])
    (output/'M1.1_findings.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    (output/'M1.1_findings.md').chmod(0o600)
    repro=['# M1.1 reproducibility','','Run with `dtdre audit-m11 --data-root <external-data-root> --workers N` after installing `.[audit]`.','','Source archives remain untouched. Derived members are checked against archive checksums; all participant data stay external.','',f'- Git revision: `{p["git_revision"]}`; working tree dirty: {p["working_tree_dirty"]}',f'- Runtime through QC and figures: {p["runtime_seconds"]:.2f} s',f'- Peak parent RSS: {p["peak_parent_rss_bytes"]/2**20:.1f} MiB; maximum child RSS: {p["peak_child_rss_bytes"]/2**20:.1f} MiB (not simultaneous aggregate)',f'- Python/platform: {p["python"]}, {p["platform"]}',f'- Dependencies: {p["package_versions"]}',f'- Configuration: {p["configuration"]}',f'- Cohort cross-check: {qc["independent_cohort_crosscheck"]}', '', '## Source SHA-256', '']
    repro += [f'- `{r["filename"]}`: `{r["sha256"]}`' for r in inventory]
    repro += ['', 'Source module hashes, nested archive checksums, configuration and artifact verification are stored in qc_summary.json and archive_checksums.csv. Endpoint processing uses documented NA missingness only. No class values, model fitting or simulations were performed.']
    (output/'M1.1_reproducibility.md').write_text('\n'.join(repro)+'\n',encoding='utf-8')
    (output/'M1.1_reproducibility.md').chmod(0o600)


def verify_artifacts(output: Path, qc: dict) -> dict:
    import pyarrow.parquet as pq
    from PIL import Image
    errors, hashes = [], {}
    required = list(REQUIRED_FILES) + [f'figures/{stem}.{ext}' for stem in FIGURE_STEMS for ext in ('png','pdf')]
    for name in required:
        path = output/name
        if not path.is_file() or path.stat().st_size == 0:
            errors.append(f'missing_or_empty:{name}'); continue
        try:
            if path.suffix == '.csv':
                with path.open(newline='',encoding='utf-8') as stream:
                    reader=csv.DictReader(stream); fields=reader.fieldnames
                    if not fields: errors.append(f'no_csv_header:{name}')
                    for _ in reader: pass
            elif path.suffix=='.png':
                with Image.open(path) as im: im.verify()
            elif path.suffix=='.pdf':
                raw=path.read_bytes()
                if not raw.startswith(b'%PDF-') or b'%%EOF' not in raw[-1024:]: errors.append(f'invalid_pdf:{name}')
                if b'/Subtype /Image' in raw:
                    errors.append(f'raster_image_in_vector_pdf:{name}')
            elif path.suffix=='.json': json.loads(path.read_text())
            elif path.suffix=='.parquet':
                table=pq.read_table(path)
                if any(name.casefold().startswith(('ilae_year','engel_class','outcome_class')) for name in table.column_names): errors.append('endpoint_label_in_manifest')
                rows=table.to_pylist()
                for stage,count in qc['cumulative_flow'].items():
                    if sum(row.get(stage) is True for row in rows)!=count: errors.append(f'manifest_cohort_mismatch:{stage}')
            else: path.read_text(encoding='utf-8')
            if name!='qc_summary.json': hashes[name]=hashlib.sha256(path.read_bytes()).hexdigest()
        except Exception as exc: errors.append(f'unreadable:{name}:{type(exc).__name__}')
    with (output/'connectivity_qc.csv').open(newline='') as stream:
        matrix_rows=list(csv.DictReader(stream))
    if len(matrix_rows)!=qc['extraction']['network_csv_files']: errors.append('matrix_count_mismatch')
    if sum(r.get('qc_status')=='PASS' for r in matrix_rows)!=qc['connectivity_qc']['valid_matrices']: errors.append('matrix_pass_count_mismatch')
    with (output/'cohort_flow.csv').open(newline='') as stream:
        flow=list(csv.DictReader(stream))
    if {r['stage']:int(r['count']) for r in flow if r['flow_type']=='cumulative'} != qc['cumulative_flow']: errors.append('cohort_flow_mismatch')
    return {'status':'FAIL' if errors else 'PASS','files_expected':len(required),'files_verified':len(required)-len([e for e in errors if e.startswith(('missing_or_empty','unreadable'))]),'errors':errors,'sha256_excluding_self':hashes}
