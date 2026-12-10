import pandas as pd
import numpy as np
from pathlib import Path
from typing import List
import argparse

from dutils import extract_patient_id, get_logger


logger = get_logger(filepath='/camel_nki_uu_mount/CAMEL/logs/02_process_clinical_logfile.txt', logger='logger')



def fill_gender(df, cancer_col='cancer_type', gender_col='gender'):
    """
    Fills in gender based on cancer type.
    
    Parameters:
        df (pd.DataFrame): DataFrame containing cancer information.
        cancer_col (str): Column name for cancer type.
        gender_col (str): Column name to fill with gender.
    
    Returns:
        pd.DataFrame: Updated DataFrame with gender filled.
    """
    # Create a copy to avoid modifying original df
    df = df.copy()
    
    # Fill gender based on cancer type
    df.loc[df[cancer_col].isin(['TCGA-OV', 'TCGA-UCEC', 'TCGA-CESC']), gender_col] = 'female'
    df.loc[df[cancer_col] == 'TCGA-PRAD', gender_col] = 'male'
    
    return df


def clean_survival_data(
    df,
    sample_col='sample',
    vital_col='vital_status',
    death_col='days_to_death',
    follow_col='days_to_last_follow_up',
    infer_missing_vital=True,
    drop_negative_time=True,
    verbose=True
):
    """
    Clean survival fields and produce:
      - event: 1 if dead, 0 if alive
      - OS: days_to_death if dead else days_to_last_followup

    Rules implemented:
      1) If vital_status is NaN and both time fields are NaN -> drop row.
      2) If vital_status == 'Alive' but days_to_last_followup is NaN -> drop row.
      3) If vital_status == 'Dead'  but days_to_death is NaN -> drop row.
      4) Map Alive->0, Dead->1.
      5) If infer_missing_vital=True and vital is NaN but one time exists, infer status.
    Returns cleaned_df, report_dict.
    """
    df = df.copy()  # avoid mutating input
    report = {'initial_rows': len(df), 'dropped_infer_both_missing': 0,
              'dropped_alive_no_followup_time': 0, 'dropped_dead_no_death_time': 0,
              'dropped_negative_time': 0, 'final_rows': None}

    # Normalize vital_status: strip and lowercase
    df[vital_col] = df[vital_col].astype(object).where(df[vital_col].notna(), None)
    df[vital_col] = df[vital_col].apply(lambda x: x.strip().lower() if isinstance(x, str) else x)

    # Map common synonyms to canonical 'alive'/'dead'
    def _canon_vs(x):
        if x is None:
            return None
        if x in ('dead', 'deceased', 'died', 'death'):
            return 'dead'
        if x in ('alive', 'living', 'alive '):
            return 'alive'
        return x  # leave unknown strings as-is (will be handled downstream)

    df[vital_col] = df[vital_col].map(_canon_vs)

    # Make sure numeric time columns are numeric (coerce errors to NaN)
    df[death_col] = pd.to_numeric(df[death_col], errors='coerce')
    df[follow_col] = pd.to_numeric(df[follow_col], errors='coerce')

    # Step A: drop rows where vital_status is missing AND both times are missing
    mask_all_missing = df[vital_col].isna() & df[death_col].isna() & df[follow_col].isna()
    report['dropped_infer_both_missing'] = int(mask_all_missing.sum())
    df = df.loc[~mask_all_missing].copy()

    # Step B: infer vital_status where missing but one time exists (optional)
    if infer_missing_vital:
        inf_dead = df[vital_col].isna() & df[death_col].notna()
        inf_alive = df[vital_col].isna() & df[follow_col].notna()
        df.loc[inf_dead, vital_col] = 'dead'
        df.loc[inf_alive, vital_col] = 'alive'
        # if both times exist and vital is NaN, prefer death if days_to_death>0 (rare)
        both_times = df[vital_col].isna() & df[death_col].notna() & df[follow_col].notna()
        if both_times.any():
            df.loc[both_times & (df[death_col] >= 0), vital_col] = 'dead'
            df.loc[both_times & (df[death_col].isna()), vital_col] = 'alive'

    # Step C: drop rows with invalid vital_status values (not 'alive'/'dead')
    valid_mask = df[vital_col].isin(['alive', 'dead'])
    # rows with unknown vital status but a time might have been left - drop them
    invalid_count = int((~valid_mask).sum())
    if invalid_count:
        if verbose:
            print(f"Warning: dropping {invalid_count} rows with invalid '{vital_col}' values.")
        df = df.loc[valid_mask].copy()

    # Step D: if Alive but no follow-up -> drop
    mask_alive_no_follow = (df[vital_col] == 'alive') & (df[follow_col].isna())
    report['dropped_alive_no_followup'] = int(mask_alive_no_follow.sum())
    df = df.loc[~mask_alive_no_follow].copy()

    # Step E: if Dead but no days_to_death -> drop
    mask_dead_no_death = (df[vital_col] == 'dead') & (df[death_col].isna())
    report['dropped_dead_no_death'] = int(mask_dead_no_death.sum())
    df = df.loc[~mask_dead_no_death].copy()

    # Step F: encode event (Dead=1, Alive=0)
    df['event'] = df[vital_col].map({'dead': 1, 'alive': 0}).astype(int)

    # Step G: compute OS
    df['OS'] = df.apply(
        lambda row: row[death_col] if row['event'] == 1 else row[follow_col],
        axis=1
    )

    # Step H: drop NaN or negative OS if requested
    if drop_negative_time:
        mask_bad_time = df['OS'].isna() | (df['OS'] < 0)
        report['dropped_negative_time'] = int(mask_bad_time.sum())
        df = df.loc[~mask_bad_time].copy()

    report['final_rows'] = len(df)
    if verbose:
        print("Clean survival report:", report)

    # reset index and return
    return df.reset_index(drop=True), report



def process_clinical_single(df: pd.DataFrame) -> pd.DataFrame:
    """Cleaning of clinical tables."""
    df = df.copy()
    df['sample'] = df['sample'].astype(str).str.strip()
    df['patient_id'] = df['sample'].apply(lambda x: extract_patient_id(x))
    
    # Rename and filter columns of interest
    col_names_map = {'patient_id':'patient_id',
                        'sample':'sample_id',
                        'project_id.project': 'project_id',
                        'tissue_type.samples':'tissue_type',
                        'vital_status.demographic':'vital_status',
                        'days_to_death.demographic':'days_to_death',
                        'days_to_last_follow_up.diagnoses':'days_to_last_follow_up',
                        'gender.demographic':'gender',
                        'race.demographic':'race',
                        'age_at_index.demographic':'age_at_index', 
                        'primary_diagnosis.diagnoses': 'primary_diagnosis',
                        'ajcc_pathologic_stage.diagnoses': 'stage',
                        'ajcc_pathologic_t.diagnoses': 'ajcc_pathologic_t',
                        'ajcc_pathologic_n.diagnoses': 'ajcc_pathologic_n',
                        'ajcc_pathologic_m.diagnoses': 'ajcc_pathologic_m',
                        'vital_status.demographic': 'vital_status',
                        'tumor_descriptor.samples':'tumor_descriptor',
                        #'is_ffpe.samples': 'is_ffpe'
                        }
    
    df = df.rename(columns=col_names_map)
    if 'figo_stage.diagnoses' in df.columns.to_list():
        df = df.rename(columns={'figo_stage.diagnoses': 'stage'})
    # Filter cols
    cols_to_keep = [col for col in list(col_names_map.values()) if col in df.columns.to_list()] 
    df = df[cols_to_keep]
    
    # Keep only Tumor samples, Primary Tumor and FFPE
    df = df[df['tissue_type'].notna() & (df['tissue_type'] != 'Normal')]
    df = df[~df['tumor_descriptor'].isin(['Recurrence', 'Metastatic'])]
    
    # Extract survival
    df, _ = clean_survival_data(df,
                                sample_col='sample_id',
                                vital_col='vital_status',
                                death_col='days_to_death',
                                follow_col='days_to_last_follow_up',
                                infer_missing_vital=True,
                                drop_negative_time=True,
                                verbose=False)
    
    # Small df version with survival info only
    #df_surv = df.loc[:, ['patient_id', 'sample_id', 'project_id', 'event', 'OS']]

    df = fill_gender(df, cancer_col='project_id', gender_col='gender')

    #return df, df_surv
    return df



def process_clinical_merged(df:pd.DataFrame):
    '''According to insights provided by EDA on clinical dfs processed by cohort and merged,
    this function performs feature engineering and other pre-processing to get to the final df'''
    # Drop columns with more than 50% missing values
    df = df.copy()

    stage_map = {
    "Stage 0": "0",
    "Stage I": "1", "Stage IA": "1", "Stage IB": "1", "Stage IS": "1",
    "Stage II": "2", "Stage IIA": "2", "Stage IIB": "2", "Stage IIC": "2",
    "Stage III": "3", "Stage IIIA": "3", "Stage IIIB": "3", "Stage IIIC": "3",
    "Stage IV": "4", "Stage IVA": "4", "Stage IVB": "4", "Stage IVC": "4",
    "Stage X": np.nan,
    "Not Reported": np.nan
    }

    path_t_map = {
        'Tis':'0', 'T0':'0',
        # T1 
        "T1": "1", "T1a": "1", "T1b": "1", "T1c": "1",
        "T1b1": "1", "T1b2": "1", "T1a1": "1",
        # T2 group
        "T2": "2", "T2a": "2", "T2b": "2", "T2c": "2",
        "T2a1": "2", "T2a2": "2",
        # T3 + T4 group
        "T3": "3", "T3a": "3", "T3b": "3", "T3c": "3",
        "T4": "3", "T4a": "3", "T4b": "3", "T4c": "3", "T4d": "3",
        # Unknown
        "TX": "X"}

    path_n_map = {
        # N0 group
        "N0": "0", "N0 (i-)": "0", "N0 (i+)": "0", "N0 (mol+)": "0",
        # N1 group
        "N1": "1", "N1a": "1", "N1b": "1", "N1c": "1", "N1mi": "1",
        # N2 group
        "N2": "2", "N2a": "2", "N2b": "2", "N2c": "2",
        # N3 group mapped into "2"
        "N3": "2", "N3a": "2", "N3b": "2", "N3c": "2",
        # Unknown
        "NX": "X"}

    path_m_map = {
        "M0": "0", "cM0 (i+)": "0",
        "M1": "1",  "M1a": "1", "M1b": "1", "M1c": "1",
        "MX": "X"}

    df['stage'] = df['stage'].map(stage_map)
    df['ajcc_pathologic_t'] = df['ajcc_pathologic_t'].map(path_t_map)
    df['ajcc_pathologic_n'] = df['ajcc_pathologic_n'].map(path_n_map)
    df['ajcc_pathologic_m'] = df['ajcc_pathologic_m'].map(path_m_map)

    # Replace "not reported" with nan
    df = df.replace(r'(?i)^\s*not reported\s*$', np.nan, regex=True)
    # # Remove duplicated patients associated always to same survival info if not using discriminating variables for vials, samples...
    # df = df[~df['patient_id'].duplicated()]
    print('Shape before: ', df.shape)
    dup_pts = df[df['patient_id'].duplicated()]['patient_id'].tolist()
    dups_samples_df = df[df['patient_id'].isin(dup_pts)]
    non_dups_samples_df = df[~df.index.isin(dups_samples_df.index)]
    deduplicated_samples_df = dups_samples_df[dups_samples_df.index.str.endswith('-01A')]
    df_final = pd.concat([deduplicated_samples_df, non_dups_samples_df])
    print('Shape after: ', df_final.shape)


    df_feat = df_final[['patient_id','project_id','gender','race',
             'age_at_index','primary_diagnosis','stage',
             'ajcc_pathologic_t','ajcc_pathologic_n','ajcc_pathologic_m']].copy()
    
    df_surv = df_final[['patient_id', 'project_id', 'event', 'OS']].copy()
    
    return df_feat, df_surv



def main():
    parser = argparse.ArgumentParser(description="Process clinical data by cohort and return a single .csv summary file.")
    parser.add_argument('--data_dir', '-d', dest='data_dir', type=str, default='/camel_nki_uu_mount/data/xena/raw', help='Input directory containing raw clinical files in cohort-specific subdirs')
    parser.add_argument('--cohorts', '-c', dest='cohorts', type=str, nargs='+', required=False, default=['BRCA','OV','KIRC','HNSC','LUAD', 'SARC', 'LUSC', 'SKCM', 'COAD', 'BLCA', 'PRAD', 'STAD', 'LIHC', 'KIRP', 'CESC'], help='Cancer cohort short codes (e.g., BLCA for Bladder Cancer)')

    args = parser.parse_args()

    DATA_DIR = Path(args.data_dir)
    OUTPUT_DIR = Path("/camel_nki_uu_mount/data/xena/processed")
    COHORTS = args.cohorts
    

    merged_clin_raw: List[pd.DataFrame] = []
    merged_clin_proc: List[pd.DataFrame] = []
    merged_surv: List[pd.DataFrame] = []

    if not DATA_DIR.exists():
        logger.info("DATA_DIR does not exist: %s.", DATA_DIR)


    for cohort in COHORTS:
        # Input dirs
        cohort_dir = DATA_DIR / f"TCGA_{cohort}"
        clin_path = cohort_dir / f"TCGA-{cohort}.clinical.tsv"
        # Output dirs
        cohort_output_dir = OUTPUT_DIR / f"TCGA_{cohort}"
        clin_proc_outpath = cohort_output_dir/ f"TCGA-{cohort}.clinical_proc.csv"
        # surv_info_outpath = OUTPUT_DIR/f"TCGA-{cohort}.survival_info.csv"
        Path.mkdir(cohort_output_dir, exist_ok=True, parents=True)

        if not clin_path.is_file():
            logger.warning("Clinical file for cohort %s not found at %s — skipping", cohort, clin_path)
            continue
        
        try:
            df_clin = pd.read_csv(clin_path, sep="\t")
            merged_clin_raw.append(df_clin)
        except Exception as e:
            logger.exception("Failed to read clinical file for %s: %s", cohort, e)
            continue
        
        logger.info("▶ Processing cohort %s", cohort)
        # Within-cohort processing
        try:    
            df_clin_proc = process_clinical_single(df_clin)
        except Exception as e:
            logger.exception("process_clinical_single failed for %s: %s", cohort, e)
            continue
        
        if 'sample_id' not in df_clin_proc.columns:
            logger.error("Survival dataframe for %s missing 'sample_id' column — skipping save", cohort)
        else:
            # Clinical data
            df_clin_proc.to_csv(clin_proc_outpath, sep=",", index=False)
            logger.info("  - Processed clinical data saved to %s", clin_proc_outpath)
            merged_clin_proc.append(df_clin_proc.set_index("sample_id"))
            # Survival data
            # df_surv.to_csv(surv_info_outpath, sep=",", index=False)
            # logger.info("  - Survival info saved to %s", surv_info_outpath)
            # merged_surv.append(df_surv.set_index("sample_id"))
            

    print("\n▶ Building pan-cancer (merged) matrices…")
    
    if merged_clin_raw:
        merged_clin_raw_df = pd.concat(merged_clin_raw, axis=0, ignore_index=False)
        #merged_clin_raw_df = merged_clin_raw_df.reset_index()
        merged_clin_raw_df.to_csv(OUTPUT_DIR / "02a_master_clinical_raw.csv")
    
    if merged_clin_proc:
        merged_clin_proc_df = pd.concat(merged_clin_proc, axis=0, ignore_index=False)
        #merged_clin_proc_df = merged_clin_proc_df.reset_index()
        merged_clin_proc_df.to_csv(OUTPUT_DIR / "02b_master_clinical_proc_bc.csv")
        # Process the unique merged clinical df 
        merged_clin_proc_final_df, surv_info_df = process_clinical_merged(merged_clin_proc_df)
        #merged_clin_proc_final_df = merged_clin_proc_final_df.reset_index()
        merged_clin_proc_final_df.to_csv(OUTPUT_DIR / "02c_master_clinical_proc_final.csv")    # Processed by cohort
        surv_info_df.reset_index().to_csv(OUTPUT_DIR / "master_survival_info.csv", sep=",", index=False)
        logger.info("  - Survival info saved to %s", OUTPUT_DIR / "master_survival_info.csv")

    # if merged_surv:
    #     merged_surv_df = pd.concat(merged_surv, axis=0, ignore_index=False)  
    #     merged_surv_df.to_csv(OUTPUT_DIR / "master_survival_info.csv") 

main()

# if __name__ == "__main__":
#     main()