# src/camel/data/05_match_modalities.py

"""
Matches clinical, survival, RNAseq and WSI metadata to produce:
 - patient_modalities.csv (one row per patient with modality flags)
 - modality_summary_by_cohort.csv (counts + proportions per project_id)
"""

import pandas as pd
import numpy as np
import argparse
from pathlib import Path
from dutils import get_logger
from datetime import datetime
import os 
import json


logger = get_logger(filepath='/camel_nki_uu_mount/CAMEL/logs/05_match_modalities_logfile.txt', logger='logger')


def save_modalities_info(
    pid_df: pd.DataFrame,
    sample_df: pd.DataFrame,
    cohort_df: pd.DataFrame,
    output_path: str = "/camel_nki_uu_mount/data/05_modalities_info.json",
):
    """
    Save summary info about the modality-matching results to a JSON file.
    Mirrors save_dataset_info() from 03_process_rna.py.
    """
    modality_cols = ['clinical', 'wsi', 'rna', 'full']

    # ── Patient-level stats ──────────────────────────────────────────────────
    pid_counts   = pid_df[modality_cols].sum().astype(int).to_dict()
    pid_props    = (pid_df[modality_cols].mean().round(4)).to_dict()
    censored_all = int((pid_df['event'] == 0).sum())
    censored_full= int((pid_df.loc[pid_df['full'] == 1, 'event'] == 0).sum())

    # ── Sample-level stats ───────────────────────────────────────────────────
    sample_counts = sample_df[modality_cols].sum().astype(int).to_dict()
    n_slides      = int(sample_df['slide_id'].notna().sum())
    n_unique_slides = int(sample_df['slide_id'].nunique())

    # ── Cohort-level ─────────────────────────────────────────────────────────
    cohort_records = cohort_df.set_index('project_id').to_dict(orient='index')

    info = {
        "generated_at": datetime.now().isoformat(),

        "patient_level": {
            "n_patients": int(pid_df.shape[0]),
            "n_cohorts":  int(pid_df['project_id'].nunique()),
            "modality_counts":      pid_counts,
            "modality_proportions": pid_props,
            "survival": {
                "n_events":              int((pid_df['event'] == 1).sum()),
                "n_censored_all":        censored_all,
                "n_censored_full_only":  censored_full,
                "pct_censored_all":      round(censored_all  / max(pid_df.shape[0], 1) * 100, 2),
                "pct_censored_full_only":round(censored_full / max(pid_counts['full'], 1) * 100, 2),
            },
        },

        "sample_level": {
            "n_samples":        int(sample_df.shape[0]),
            "n_slides_total":   n_slides,
            "n_slides_unique":  n_unique_slides,
            "modality_counts":  sample_counts,
        },

        "cohort_level": cohort_records,

        "missing_data": {
            "pid_df":    {col: int(n) for col, n in pid_df.isnull().sum().items() if n > 0},
            "sample_df": {col: int(n) for col, n in sample_df.isnull().sum().items() if n > 0},
        },

        "memory": {
            "pid_df_mb":    round(pid_df.memory_usage(deep=True).sum()    / 1024**2, 2),
            "sample_df_mb": round(sample_df.memory_usage(deep=True).sum() / 1024**2, 2),
        },
    }

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(info, f, indent=2)

    # ── Pretty console summary ───────────────────────────────────────────────
    pl = info["patient_level"]
    sl = info["sample_level"]
    sv = pl["survival"]
    logger.info("=" * 60)
    logger.info("  📋  MODALITY MATCHING INFO SAVED")
    logger.info("=" * 60)
    logger.info(f"  📁 Output   : {output_path}")
    logger.info(f"  🗓  Date     : {info['generated_at']}")
    logger.info(f"  👤 Patients : {pl['n_patients']:,}  |  🧪 Cohorts: {pl['n_cohorts']}")
    logger.info(f"  🔬 Samples  : {sl['n_samples']:,}  |  🖼  Slides : {sl['n_slides_unique']:,} unique")
    logger.info('')
    logger.info(f"  {'Modality':<12} {'Patients':>10} {'Proportion':>12}  {'Samples':>10}")
    logger.info(f"  {'-'*48}")
    for m in modality_cols:
        logger.info(f"  {m:<12} {pl['modality_counts'][m]:>10,} {pl['modality_proportions'][m]:>12.1%}  {sl['modality_counts'][m]:>10,}")
    logger.info('')
    logger.info(f"  ⏱  Survival  — events: {sv['n_events']:,} | censored (all): {sv['n_censored_all']:,} ({sv['pct_censored_all']:.1f}%)")
    logger.info(f"               — censored (full-modality only): {sv['n_censored_full_only']:,} ({sv['pct_censored_full_only']:.1f}%)")
    logger.info('')
    logger.info(f"  📊 Per-cohort breakdown:")
    logger.info(f"  {'Project':<15} {'Total':>7} {'Full':>7} {'Full%':>8} {'Censored':>10} {'Cens%':>8}")
    logger.info(f"  {'-'*58}")
    for proj, row in cohort_records.items():
        logger.info(f"  {proj:<15} {row['total']:>7,} {row['full']:>7,} {row['full_prop']:>8.1%} {row['full_censored']:>10,} {row['full_censored_prop']:>8.1%}")
    logger.info("=" * 60)

    return info

def edit_summary_table(df, logger):
    # 4) Create a single project_id column from clinical (authority) but keep the others for diagnostics
    df['project_id'] = df['project_id_clin']
    
    # 5) Keep other project columns for mismatch diagnostics, then drop temp cols if desired
    proj_cols = [c for c in ['project_id_clin', 'project_id_surv', 'proj_rna', 'proj_wsi'] if c in df.columns]
    # show conflicts where present and different
    conflict_mask = df[proj_cols].notna().any(axis=1) & (df[proj_cols].nunique(axis=1) > 1)
    if conflict_mask.any():
        logger.warning(f"⚠️ {conflict_mask.sum()} patients have conflicting project_id values across sources.")
        # optionally display examples: patient_modalities_df.loc[conflict_mask, ['patient_id'] + proj_cols].head(20)
    # 6) Convert presence flags (preserve NaNs -> visible)
    df['clinical'] = df['clinical'].notna().astype(int)
    df['wsi'] = df['wsi'].notna().astype(int)
    df['rna'] = df['rna'].notna().astype(int)
    df['full'] = (df[['clinical','wsi','rna']].eq(1).all(axis=1)).astype(int)
    df = df.drop(columns=proj_cols,errors='ignore')

    return df

def pid_and_sample_summary_tables_old(clin_df, surv_df, rna_df=None, wsi_df=None, logger=None):
    "Produces summary table of available modalities at patient-level"
    # 2) Start from clinical metadata (project_id_clin is authoritative)
    clinical_metadata = clin_df[['patient_id', 'project_id', 'sample_id']].copy().assign(clinical=1)
    unique_clinical_pids = clin_df['patient_id'].unique().tolist()
    unique_clinical_samples = clin_df['sample_id'].unique().tolist()

    assert clinical_metadata['patient_id'].duplicated().sum()==0, "Duplicated patient_id in clinical_df"
    assert set(clinical_metadata['project_id']) == set((surv_df['project_id'])), "Clinical and survival df has mismsatching info"  # Check same values, same index, same order
    assert surv_df['sample_id'].nunique() == surv_df.shape[0], "Duplicated sample_id in survival_df"  # assert all sample_id are unique
    
    dedup_rna = pd.DataFrame(columns=['patient_id', 'sample_id', 'project_id'])
    dedup_wsi = pd.DataFrame(columns=['patient_id', 'sample_id', 'project_id', 'slide_path'])   

    if rna_df is not None:
        # Deduplicated RNA keeping only unique samples_id present in clinical_df
        rna_clin_matched = rna_df[rna_df['sample_id'].isin(unique_clinical_samples)]
        dedup_rna = rna_clin_matched[['patient_id', 'sample_id','project_id']].drop_duplicates(subset='sample_id')

    if wsi_df is not None:
        # Keep only slides coming from sample_id present in clinical_df, then drop duplicated sample_ids 
        # (we need only one slide per patient to count number of patients with wsi modality)
        wsi_clin_matched = wsi_df[wsi_df['sample_id'].isin(unique_clinical_samples)]
        dedup_wsi = wsi_clin_matched[['patient_id', 'sample_id', 'project_id', 'slide_path']].drop_duplicates(subset='sample_id')
    
    # 3a) Outer-merge everything on patient_id only (preserve NaNs for inspection)
    pid_df = clinical_metadata.rename(columns={'project_id':'project_id_clin'})\
        .merge(surv_df.drop(columns=['sample_id'], errors='ignore').rename(columns={'project_id':'project_id_surv'}), on='patient_id', how='outer')\
        .merge(dedup_wsi.rename(columns={'slide_path':'wsi', 'project_id':'proj_wsi'}), on='patient_id', how='outer')\
        .merge(dedup_rna.rename(columns={'sample_id':'rna', 'project_id':'proj_rna'}), on='patient_id', how='outer')
    

    sample_df = clinical_metadata.rename(columns={'project_id':'project_id_clin'})\
        .merge(surv_df.rename(columns={'project_id':'project_id_surv'}), on=['sample_id', 'patient_id'], how='outer')\
        .merge(dedup_rna.assign(rna=1).rename(columns={'project_id':'proj_rna'}), on=['sample_id', 'patient_id'], how='outer')\
        .merge(wsi_clin_matched[['patient_id', 'project_id', 'sample_id', 'slide_id']].assign(wsi=1).rename(columns={'project_id':'proj_wsi'}), on=['sample_id', 'patient_id'], how='outer')
    
    pid_df = edit_summary_table(pid_df, logger=logger)[['patient_id', 'project_id', 'clinical', 'wsi', 'rna', 'full', 'OS', 'event']]
    sample_df = edit_summary_table(sample_df, logger=logger)[['slide_id','sample_id','patient_id', 'project_id', 'clinical', 'wsi', 'rna', 'full', 'OS', 'event']]
    
    return pid_df, sample_df


def pid_and_sample_summary_tables(clin_df, surv_df, rna_df=None, wsi_df=None, logger=None):
    "Produces summary table of available modalities at patient-level"

    # ── Input validation ─────────────────────────────────────────────────────
    assert 'patient_id' in clin_df.columns, "clinical_df missing 'patient_id'"
    assert 'patient_id' in surv_df.columns, "surv_df missing 'patient_id'"
    assert clin_df['patient_id'].duplicated().sum() == 0, "Duplicated patient_id in clinical_df"

    # Bug 6 fix: guard before access
    if 'sample_id' in surv_df.columns:                                                          
        assert surv_df['sample_id'].nunique() == surv_df.shape[0], "Duplicated sample_id in survival_df"
    # Bug 1 fix: index-independent but duplicate-aware
    assert sorted(clin_df['project_id'].tolist()) == sorted(surv_df['project_id'].tolist()), "Clinical and survival df have mismatching project_id values"  
        

    # ── Clinical base ────────────────────────────────────────────────────────
    clinical_metadata = clin_df[['patient_id', 'project_id', 'sample_id']].copy().assign(clinical=1)
    unique_clinical_pids     = clin_df['patient_id'].unique().tolist()
    unique_clinical_samples  = clin_df['sample_id'].unique().tolist()

    # ── RNA (optional) ───────────────────────────────────────────────────────
    dedup_rna = pd.DataFrame(columns=['patient_id', 'sample_id', 'project_id'])   # Bug 2 fix: safe default so merges below never NameError
    if rna_df is not None:
        required_rna_cols = {'patient_id', 'sample_id', 'project_id'}
        assert required_rna_cols.issubset(rna_df.columns), \
            f"rna_df missing columns: {required_rna_cols - set(rna_df.columns)}"
        rna_clin_matched = rna_df[rna_df['sample_id'].isin(unique_clinical_samples)]
        dedup_rna = rna_clin_matched[['patient_id', 'sample_id', 'project_id']].drop_duplicates(subset='sample_id')
        if logger:
            logger.info(f"  ▶ RNA: {len(dedup_rna):,} unique samples matched to clinical")

    # ── WSI (optional) ───────────────────────────────────────────────────────
    dedup_wsi        = pd.DataFrame(columns=['patient_id', 'sample_id', 'project_id', 'slide_path'])   # Bug 2+3 fix: safe defaults
    wsi_clin_matched = pd.DataFrame(columns=['patient_id', 'project_id', 'sample_id', 'slide_id'])     # Bug 3 fix
    if wsi_df is not None:
        required_wsi_cols = {'patient_id', 'sample_id', 'project_id', 'slide_path', 'slide_id'}        # assert all original expected cols exist
        assert required_wsi_cols.issubset(wsi_df.columns), \
            f"wsi_df missing columns: {required_wsi_cols - set(wsi_df.columns)}"
        wsi_clin_matched = wsi_df[wsi_df['sample_id'].isin(unique_clinical_samples)]
        dedup_wsi = wsi_clin_matched[['patient_id', 'sample_id', 'project_id', 'slide_path']].drop_duplicates(subset='sample_id')  # identical to original
        if logger:
            logger.info(f"  ▶ WSI: {len(dedup_wsi):,} unique samples matched to clinical")

    # ── Patient-level merge ──────────────────────────────────────────────────
    pid_df = (
        clinical_metadata.rename(columns={'project_id': 'project_id_clin'})
        .merge(
            surv_df.drop(columns=['sample_id'], errors='ignore')
                   .rename(columns={'project_id': 'project_id_surv'}),
            on='patient_id', how='outer'
        )
        .merge(
            dedup_wsi.rename(columns={'slide_path': 'wsi', 'project_id': 'proj_wsi'}),
            on='patient_id', how='outer'
        )
        .merge(
            dedup_rna.rename(columns={'sample_id': 'rna', 'project_id': 'proj_rna'}),
            on='patient_id', how='outer'
        )
    )

    # ── Sample-level merge ───────────────────────────────────────────────────
    sample_df = (
        clinical_metadata.rename(columns={'project_id': 'project_id_clin'})
        .merge(
            surv_df.rename(columns={'project_id': 'project_id_surv'}),
            on=['sample_id', 'patient_id'], how='outer'
        )
        .merge(
            dedup_rna.assign(rna=1).rename(columns={'project_id': 'proj_rna'}),
            on=['sample_id', 'patient_id'], how='outer'
        )
        .merge(
            wsi_clin_matched[['patient_id', 'project_id', 'sample_id', 'slide_id']]   # identical to original
                            .assign(wsi=1)
                            .rename(columns={'project_id': 'proj_wsi'}),
            on=['sample_id', 'patient_id'], how='outer'
        )
    )

    # ── Post-merge checks ────────────────────────────────────────────────────
    if logger:
        n_no_project = pid_df['project_id_clin'].isna().sum()
        if n_no_project:
            logger.warning(f"⚠️ {n_no_project} patients have no project_id after merge")
        missing_pid    = [c for c in ['patient_id', 'project_id', 'clinical', 'wsi', 'rna', 'full', 'OS', 'event'] if c not in pid_df.columns]
        missing_sample = [c for c in ['slide_id', 'sample_id', 'patient_id', 'project_id', 'clinical', 'wsi', 'rna', 'full', 'OS', 'event'] if c not in sample_df.columns]
        if missing_pid:
            logger.warning(f"⚠️ Expected columns missing from pid_df after merge: {missing_pid}")
        if missing_sample:
            logger.warning(f"⚠️ Expected columns missing from sample_df after merge: {missing_sample}")

    # ── Finalise — identical column selection as original ────────────────────
    pid_df    = edit_summary_table(pid_df,    logger=logger)[['patient_id', 'project_id', 'clinical', 'wsi', 'rna', 'full', 'OS', 'event']]
    sample_df = edit_summary_table(sample_df, logger=logger)[['slide_id', 'sample_id', 'patient_id', 'project_id', 'clinical', 'wsi', 'rna', 'full', 'OS', 'event']]

    if logger:
        logger.info(f"  ▶ pid_df    : {pid_df.shape[0]:,} patients × {pid_df.shape[1]} cols")
        logger.info(f"  ▶ sample_df : {sample_df.shape[0]:,} samples  × {sample_df.shape[1]} cols")

    return pid_df, sample_df


def summary_table_cohort_level(summary_table_pid):
    df = (summary_table_pid.groupby('project_id')\
    .agg(
        total=('patient_id', 'count'),
        clinical=('clinical', 'sum'),
        wsi=('wsi', 'sum'),
        rna=('rna', 'sum'),
        full=('full', 'sum'),
        tot_censored=('event', lambda x: (x == 0).sum()),   # tot_censored: count rows where event == 0 (censored)
        ).reset_index())

    # Compute censored among patients who have all modalities (full == 1)
    full_censored = (
        summary_table_pid[summary_table_pid['full'] == 1]
        .groupby('project_id')['event']
        .apply(lambda x: (x == 0).sum())
        .rename('full_censored'))
    # Merge the conditional censored counts; fill missing with 0
    df = df.merge(full_censored, on='project_id', how='left').fillna(0)
    df['full_censored'] = df['full_censored'].astype(int)
    # add proportions
    for col in ['clinical', 'wsi', 'rna', 'full', 'tot_censored']:
        df[f'{col}_prop' ] = (df[col] / df['total']).round(3)
    df['full_censored_prop'] = (df['full_censored'] / df['full'].replace(0, pd.NA)).round(3)
    df = df.sort_values(by=['full','full_prop'], ascending=False).reset_index()
    
    return df


def filter_full_modality_slides(df):
    has_wsi = df['wsi'].astype(int).eq(1)
    has_rna = df['rna'].astype(int).eq(1)
    has_slid = df["slide_id"].notna() & (df["slide_id"].astype(str).str.len() > 0)
    slides = df.loc[has_wsi & has_slid & has_rna].copy()
    return slides

def init_full_slid_index_table(df):
    """build a slide-level index straight from modalities_by_sample"""
    slides = filter_full_modality_slides(df)
    # Standardize fields
    slides = slides.rename(columns={'OS':'time'})
    slides["event"] = slides["event"].astype(int)
    index_df = slides.drop_duplicates().reset_index(drop=True)
    # initialize CV fields
    # index_df["fold"] = -1
    # index_df["split"] = "cv"

    return index_df


def main(args):
   
    # Convert CLI paths to Path objects for safer ops
    MASTER_CLINICAL_DIR = Path(args.clin_path)
    MASTER_SURVIVAL_INFO = Path(args.surv_path)
    MASTER_RNA_DIR = Path(args.rna_path)
    MASTER_WSI_DIR = Path(args.wsi_path)
    OUTPUT_DIR = Path("/camel_nki_uu_mount/data")
    
    # Basic checks: ensure input files exist (fail fast with informative log)
    for p in (MASTER_CLINICAL_DIR, MASTER_SURVIVAL_INFO, MASTER_RNA_DIR, MASTER_WSI_DIR):
        if not p.exists():
            logger.error(f"Missing input file: {p}")
            raise FileNotFoundError(f"Input file not found: {p}")
        
    logger.info('Reading .csv files')
    clinical_df = pd.read_csv(MASTER_CLINICAL_DIR)
    surv_df = pd.read_csv(MASTER_SURVIVAL_INFO)
    rna_df = pd.read_csv(MASTER_RNA_DIR, usecols=['patient_id', 'sample_id', 'project_id'])
    wsi_df = pd.read_csv(MASTER_WSI_DIR)        # wsi was already matched with clinical to retrieve project_id


    # ------------------------------------------------------------------------
    # Build summary of available modalities patient-level & sample-level
    # ------------------------------------------------------------------------

    modalities_by_pid, modalities_by_sample = pid_and_sample_summary_tables(clinical_df, surv_df, rna_df, wsi_df)
    # Save per-patient table 
    pid_out_fn = OUTPUT_DIR/'05a_modalities_by_pids.csv'
    modalities_by_pid.to_csv(pid_out_fn)
    logger.info(f'✅ 05a_modalities_by_pids.csv saved to {pid_out_fn}')
    # Save per-sample table 
    sample_out_fn = OUTPUT_DIR/'05b_modalities_by_samples.csv'
    modalities_by_sample.to_csv(sample_out_fn)
    logger.info(f'✅ 05b_modalities_by_samples.csv saved to {sample_out_fn}')


    # Save tables of patients and samples with all modalities
    # full_pids = modalities_by_pid[modalities_by_pid['full']==1].reset_index(drop=True)
    # full_pids.to_csv(OUTPUT_DIR/'05d_full_pids_df.csv')
    # logger.info(f"✅ 05d_full_patients.csv saved to {OUTPUT_DIR/'05b_full_pids.csv'}")

    # full_sids = modalities_by_sample[modalities_by_sample['full']==1].reset_index(drop=True)
    # full_sids.to_csv(OUTPUT_DIR/'05e_full_sample_ids_df.csv')
    # logger.info(f"✅ 05e_full_patients.csv saved to {OUTPUT_DIR/'05b_full_pids.csv'}")

    # ------------------------------------------------------
    # Build cohort-level summary
    # ------------------------------------------------------
    modalities_by_cohort = summary_table_cohort_level(modalities_by_pid)

    logger.info('Saving cohort-level summary table...')
    summary_out_fn = OUTPUT_DIR/'05c_modalities_by_cohort.csv'
    modalities_by_cohort.to_csv(summary_out_fn)
    logger.info(f'✅ Saved to {summary_out_fn}')

    # --------------------------------------------------------------------------------------
    # Slide-level index matched table (samples with all modalties, indexed by slide_id)
    # --------------------------------------------------------------------------------------

    slide_index_table = init_full_slid_index_table(modalities_by_sample)
    slide_index_table.to_csv(OUTPUT_DIR/'05d_full_slid_table.csv')
    logger.info(f"✅ Saved to {OUTPUT_DIR/'05d_full_slid_table.csv'}")

    save_modalities_info(
        pid_df=modalities_by_pid,
        sample_df=modalities_by_sample,
        cohort_df=modalities_by_cohort,
        output_path=str(OUTPUT_DIR / "05_modalities_info.json"),
    )
    logger.info("✅ Modalities summary info saved")

# if __name__ == "__main__":
#     parser = argparse.ArgumentParser(description="""Matches clinical data (02c_master_clinical_proc_final.csv) with survival info (master_survival_info.csv),
#                                      RNAseq (12_master_logcpm_filt.csv), and wsi paths file (master_wsi_paths.csv) to find patients intersections.
#                                      Outputs a summary with number of patients by modality for each cancer cohort, with proportion of censored patients.""")
    
#     parser.add_argument('--clin_path', '-c', dest='clin_path', type=str, default='/camel_nki_uu_mount/data/xena/processed/02c_master_clinical_proc_final.csv', help='Path to processed master clinical .csv file.')
#     parser.add_argument('--rna_path', '-r', dest='rna_path', type=str, default='/camel_nki_uu_mount/data/xena/processed/03c_master_rnaseq_logcpm_filt.csv', help='Path to processed master rnaseq logcpm .csv file')
#     parser.add_argument('--wsi_path', '-w', dest='wsi_path', type=str, default='/camel_nki_uu_mount/data/wsi/04b_master_wsi_clin_metadata.csv', help='Path to .csv file containing paths to wsi embeddings')
#     parser.add_argument('--surv_path', '-s', dest='surv_path', type=str, default='/camel_nki_uu_mount/data/xena/processed/master_survival_info.csv', help='Path to master survival info .csv file')

#     args = parser.parse_args()

#     main(args)


from types import SimpleNamespace

args = {
    "clin_path": "/camel_nki_uu_mount/data/xena/processed/02c_master_clinical_proc_final.csv",
    "rna_path": '/camel_nki_uu_mount/data/xena/processed/03c_master_rnaseq_logcpm_filt.csv',
    "wsi_path": "/camel_nki_uu_mount/data/wsi/04b_master_wsi_clin_metadata_NVMe.csv",
    "surv_path": "/camel_nki_uu_mount/data/xena/processed/master_survival_info.csv",
}
args = SimpleNamespace(**args)

main(args)

