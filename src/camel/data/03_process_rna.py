import pandas as pd
import numpy as np
from pathlib import Path
from typing import List, Tuple
import sys
import argparse 
import re
import os
import json
from datetime import datetime

from dutils import extract_patient_id, get_logger

logger = get_logger(filepath='/camel_nki_uu_mount/CAMEL/logs/03_process_rna_logfile.txt', logger='logger')


def _log2expr_to_counts(
        log2_expr_df: pd.DataFrame,
) -> pd.DataFrame:
    return (2.0 ** log2_expr_df) - 1.0

# def _counts_to_cpm(
#         counts_df: pd.DataFrame,
# ) -> pd.DataFrame:
#     counts_sum_by_sample = counts_df.sum(axis=0)
#     cpm = counts_df.div(counts_sum_by_sample, axis=1) * 1e6
#     return cpm

def _counts_to_cpm(counts_df: pd.DataFrame) -> pd.DataFrame:
    """
    Convert raw counts -> CPM. Guard against zero total counts per sample.
    Columns are samples.
    """
    counts_sum_by_sample = counts_df.sum(axis=0)
    # replace zeros with NaN to avoid divide-by-zero (those samples will become NaN)
    counts_sum_by_sample = counts_sum_by_sample.replace(0, np.nan)
    cpm = counts_df.div(counts_sum_by_sample, axis=1) * 1e6
    return cpm

def _log2expr_to_cpm(
    log2_expr: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Convert log2(count+1) → raw_counts → CPM 
    """
    raw_counts = _log2expr_to_counts(log2_expr)
    #n_samples = raw_counts.shape[1]
    # Tot read counts by sample
    # counts_sum_by_sample = raw_counts.sum(axis=0)
    # cpm = raw_counts.div(counts_sum_by_sample, axis=1) * 1e6
    cpm = _counts_to_cpm(raw_counts)
    return cpm

def _cpm_to_log2cpm(cpm):
    return np.log2(cpm + 1.0)


def _drop_low_expression_genes(
        cpm_df: pd.DataFrame,
        min_cpm: float = 1.0,
        min_frac: float = 0.20,
        
) -> pd.DataFrame:
    n_samples = cpm_df.shape[1]
    keep = (cpm_df >= min_cpm).sum(axis=1) >= int(np.ceil(min_frac * n_samples))
    cpm_filt = cpm_df.loc[keep]
    return cpm_filt

def _base_ensembl(x: str) -> str:
    return str(x).split(".")[0]

def rename_and_collapse(
    rna: pd.DataFrame,
    genes_df: pd.DataFrame,
    id_cols: int = 2,           # number of left-most non-gene columns (e.g., sample metadata)
    agg: str = "mean"           # how to collapse duplicates: "sum" for counts, "mean" for TPM/FPKM
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    - Renames Ensembl columns to gene symbols where available.
    - Drops columns with no gene symbol.
    - Collapses duplicate gene-symbol columns using agg.
    Returns (clean_df, dropped_report_df).
    """
    # 1) Build mapping ENSG(no version) -> symbol (only non-null symbols)
    map_df = genes_df[["ENSEMBL_ID", "GENE_SYMBOL"]].dropna(subset=["GENE_SYMBOL"]).copy()
    ens2sym = dict(zip(map_df["ENSEMBL_ID"], map_df["GENE_SYMBOL"]))

    # 2) Identify gene columns and map them (strip version)
    meta_cols = list(rna.columns[:id_cols])
    gene_cols = list(rna.columns[id_cols:])
    gene_base = {c: _base_ensembl(c) for c in gene_cols}

    # columns that have a mapping (keep) and those that don’t (drop)
    mapped_cols = {c: ens2sym.get(gene_base[c]) for c in gene_cols if ens2sym.get(gene_base[c])}
    unmapped_cols = [c for c in gene_cols if gene_base[c] not in ens2sym]

    # 3) Subset to keep (drop unmapped), then rename to gene symbols
    kept = meta_cols + list(mapped_cols.keys())
    df = rna[kept].rename(columns=mapped_cols)

    # 4) Collapse duplicate gene-symbol columns
    expr = df.drop(columns=meta_cols)
    # group columns by their (now symbolic) names
    grouped = expr.groupby(expr.columns, axis=1)

    if agg == "sum":
        expr_collapsed = grouped.sum()
    elif agg == "mean":
        expr_collapsed = grouped.mean()
    elif agg == "median":
        expr_collapsed = grouped.median()
    else:
        raise ValueError("agg must be one of: 'sum', 'mean', 'median'")

    clean_df = pd.concat([df[meta_cols], expr_collapsed], axis=1)

    # 5) Prepare a simple report of what was dropped and why
    dropped_report = pd.DataFrame({
        "OLD_COLUMN": unmapped_cols,
        "ENSEMBL_BASE": [gene_base[c] for c in unmapped_cols],
        "REASON": "No gene symbol mapping"
    })

    return clean_df, dropped_report


def gene_ensembl_to_symbols(
    ensembl_ids:list,
    fields=("symbol", "name"),
    species="human",
    save:bool=True,
    filepath:str="ensembl_to_gene_symbols.csv"
):
    """
    Convert a list of Ensembl gene IDs (ENSG...) to gene symbols/names using MyGene.
    Returns: (results_list, df, unmatched_ids)
    """
    import mygene
    mg = mygene.MyGeneInfo()

    # 1) Clean & validate IDs (strip version suffixes; keep only ENSG*)
    cleaned = []
    for x in ensembl_ids:
        if not isinstance(x, str):
            continue
        base = x.split(".")[0]
        if re.match(r"^ENSG\d+$", base):
            cleaned.append(base)

    if not cleaned:
        raise ValueError("No valid Ensembl gene IDs (ENSG...) found after cleaning.")

    # 2) Query MyGene
    results = mg.querymany(
        cleaned,
        scopes="ensembl.gene",
        fields=list(fields),
        species=species
    )

    # 3) To DataFrame (normalize and ensure columns exist)
    df = pd.json_normalize(results)

    # Ensure required columns exist even if missing in results
    required_cols = ["query"] + list(fields)
    for col in required_cols:
        if col not in df.columns:
            df[col] = pd.NA

    # 4) Select & rename
    out = df[required_cols].copy()
    rename_map = {"query": "ENSEMBL_ID"}
    if "symbol" in out.columns:
        rename_map["symbol"] = "GENE_SYMBOL"
    if "name" in out.columns:
        rename_map["name"] = "GENE_NAME"
    out.rename(columns=rename_map, inplace=True)

    # 5) Preserve input order
    order = {eid: i for i, eid in enumerate(cleaned)}
    out["__order"] = out["ENSEMBL_ID"].map(order)
    out.sort_values("__order", inplace=True, kind="stable")
    out.drop(columns="__order", inplace=True)

    # 6) Save
    if save:
        out.to_csv(filepath, index=False)

    # 7) Report unmatched (no symbol AND no name)
    unmatched = out[
        (out.get("GENE_SYMBOL").isna() if "GENE_SYMBOL" in out else True) &
        (out.get("GENE_NAME").isna() if "GENE_NAME" in out else True)
    ]["ENSEMBL_ID"].tolist()

    return results, out, unmatched


def process_rnaseq_single(
    log2_expr: pd.DataFrame,
    *,
    min_cpm: float = 1.0,
    min_frac: float = 0.20,
    QC_filter: bool = True):
    """
    Per-cohort QC – identical to the original behaviour.
    """
    cpm = _log2expr_to_cpm(log2_expr)
    log2cpm = _cpm_to_log2cpm(cpm)
    
    if QC_filter:
        # Keep genes with CPM>1 in at least n% samples
        cpm_filt = _drop_low_expression_genes(cpm, min_cpm, min_frac)
        log2cpm_filt = _cpm_to_log2cpm(cpm_filt)
        return log2cpm, log2cpm_filt 
    else:
        return log2cpm 


def transpose(df: pd.DataFrame, id_name: str = "sample") -> pd.DataFrame:
    """Rows → samples, columns → features."""
    out = df.copy().T
    out.index.name = id_name
    return out.reset_index()


def save_dataset_info(df, output_path="dataset_info.json", non_gene_cols=None):
    """
    Save comprehensive information about the RNA expression dataset to a JSON file.
    
    Parameters:
        df            : The RNA expression DataFrame
        output_path   : Path to save the JSON report
        non_gene_cols : List of non-gene columns (defaults to standard metadata cols)
    """
    if non_gene_cols is None:
        non_gene_cols = ['sample_id', 'project_id', 'patient_id']

    gene_cols = [c for c in df.columns if c not in non_gene_cols]
    expr_matrix = df[gene_cols]

    # ── Basic shape ──────────────────────────────────────────────────────────
    info = {
        "generated_at": datetime.now().isoformat(),
        "shape": {
            "n_samples": int(df.shape[0]),
            "n_columns_total": int(df.shape[1]),
            "n_gene_columns": len(gene_cols),
            "n_metadata_columns": len(non_gene_cols),
        },

        # ── Metadata columns ─────────────────────────────────────────────────
        "metadata_columns": non_gene_cols,

        # ── Cohort / project breakdown ───────────────────────────────────────
        "cohorts": {
            "n_unique": int(df['project_id'].nunique()),
            "counts": df['project_id'].value_counts().to_dict(),
            "proportions": df['project_id'].value_counts(normalize=True).round(4).to_dict(),
        },

        # ── Patient & sample uniqueness ──────────────────────────────────────
        "sample_uniqueness": {
            "n_unique_samples": int(df['sample_id'].nunique()),
            "n_unique_patients": int(df['patient_id'].nunique()),
            "duplicate_samples": int(df.duplicated(subset='sample_id').sum()),
            "sample_types": df['sample_id'].str[-3:].value_counts().to_dict()  # e.g. 01A, 01B
        },

        # ── Expression value statistics (across all genes × samples) ─────────
        "expression_stats": {
            "global_mean":   round(float(expr_matrix.values.mean()), 6),
            "global_median": round(float(pd.Series(expr_matrix.values.ravel()).median()), 6),
            "global_std":    round(float(expr_matrix.values.std()), 6),
            "global_min":    round(float(expr_matrix.values.min()), 6),
            "global_max":    round(float(expr_matrix.values.max()), 6),
        },

        # ── Per-gene summary (mean expression across samples) ────────────────
        "gene_expression_summary": {
            "mean_per_gene_stats": {
                "mean":   round(float(expr_matrix.mean(axis=0).mean()), 6),
                "std":    round(float(expr_matrix.mean(axis=0).std()), 6),
                "min":    round(float(expr_matrix.mean(axis=0).min()), 6),
                "max":    round(float(expr_matrix.mean(axis=0).max()), 6),
            },
            "top10_highest_mean_genes": expr_matrix.mean(axis=0).nlargest(10).round(6).to_dict(),
            "top10_lowest_mean_genes":  expr_matrix.mean(axis=0).nsmallest(10).round(6).to_dict(),
            "top10_most_variable_genes": expr_matrix.var(axis=0).nlargest(10).round(6).to_dict(),
        },

        # ── Missing data ─────────────────────────────────────────────────────
        "missing_data": {
            "total_missing_values": int(df.isnull().sum().sum()),
            "columns_with_missing": {
                col: int(n) for col, n in df.isnull().sum().items() if n > 0
            },
            "pct_complete": round(float(df.notna().mean().mean() * 100), 4),
        },

        # ── Data types ───────────────────────────────────────────────────────
        "dtypes": {
            "metadata": {col: str(df[col].dtype) for col in non_gene_cols},
            "gene_columns_dtype": str(expr_matrix.dtypes.unique()[0])
                                  if expr_matrix.dtypes.nunique() == 1
                                  else expr_matrix.dtypes.value_counts().to_dict(),
        },

        # ── Memory usage ─────────────────────────────────────────────────────
        "memory": {
            "total_mb": round(df.memory_usage(deep=True).sum() / 1024**2, 2),
        },
    }

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(info, f, indent=2)

    # ── Pretty console summary ───────────────────────────────────────────────
    print("=" * 55)
    print("  📋  DATASET INFO SAVED")
    print("=" * 55)
    print(f"  📁 Output : {output_path}")
    print(f"  🗓  Date   : {info['generated_at']}")
    print(f"  📐 Shape  : {info['shape']['n_samples']} samples × "
          f"{info['shape']['n_columns_total']} columns "
          f"({info['shape']['n_gene_columns']} genes)")
    print(f"  🧬 Genes  : {info['shape']['n_gene_columns']}")
    print(f"  🧪 Cohorts ({info['cohorts']['n_unique']}):")
    for proj, count in info['cohorts']['counts'].items():
        pct = info['cohorts']['proportions'][proj] * 100
        print(f"       {proj:<20} {count:>4} samples ({pct:.1f}%)")
    print(f"  ❓ Missing : {info['missing_data']['total_missing_values']} values "
          f"({100 - info['missing_data']['pct_complete']:.2f}% incomplete)")
    print(f"  💾 Memory  : {info['memory']['total_mb']} MB")
    print("=" * 55)

    return info


def main():
    parser = argparse.ArgumentParser(description="Process RNAseq data by cohort and return a single .csv summary file.")
    parser.add_argument('--data_dir', '-d', dest='data_dir', type=str, default='/camel_nki_uu_mount/data/xena/raw', help='Input directory containing raw RNAseq files in cohort-specific subdirs')
    parser.add_argument('--cohorts', '-c', dest='cohorts', type=str, nargs='+', required=False, default=['BRCA', 'OV', 'KIRC', 'HNSC', 'LUAD', 'SARC', 'LUSC', 'SKCM', 'COAD', 'BLCA', 'PRAD', 'STAD', 'LIHC', 'KIRP', 'CESC'], help='Cancer cohort short codes (e.g., BLCA for Bladder Cancer)')
    # parser.add_argument('--cohorts', '-c', dest='cohorts', type=str, nargs='+', required=False, default=['KIRP', 'CESC'], help='Cancer cohort short codes (e.g., BLCA for Bladder Cancer)')
    parser.add_argument('--output_dir', '-o', dest='output_dir', type=str, default='/camel_nki_uu_mount/data/xena/processed', help='Output directory for processed RNAseq files')
    args = parser.parse_args()

    COHORTS = args.cohorts
    DATA_DIR = Path(args.data_dir)
    OUTPUT_DIR = Path(args.output_dir)

    

    merged_rna_raw: List[pd.DataFrame] = []
    merged_rna_logcpm: List[pd.DataFrame] = []
    merged_rna_logcpm_filt: List[pd.DataFrame] = []


    if not DATA_DIR.exists():
        logger.error("❌ DATA_DIR does not exist: %s", DATA_DIR)
        sys.exit(2)

    all_metadata_cols = ['sample_id','project_id', 'patient_id']


    for cohort in COHORTS:
        # Input dir
        cohort_dir = DATA_DIR / f"TCGA_{cohort}"
        f_path = cohort_dir / f"TCGA-{cohort}.star_counts.tsv"
        # Output dirs
        cohort_output_dir = OUTPUT_DIR / f"TCGA_{cohort}"
        f_full_outpath = cohort_output_dir / f"TCGA-{cohort}.rnaseq_full_proc.csv"
        f_filtered_outpath = cohort_output_dir / f"TCGA-{cohort}.rnaseq_filt_proc.csv"
        Path.mkdir(cohort_output_dir, exist_ok=True, parents=True)
        
        logger.info("▶️ Processing cohort %s", cohort)

        if not f_path.is_file():
            logger.warning(f"⚠️ RNAseq star_counts file for cohort {cohort} not found at {f_path} — skipping")
            continue
        
        try:
            log2_counts = pd.read_csv(f_path, sep="\t", index_col=0)
            
        except Exception as e:
            logger.exception(f"❌ Failed to read RNAseq star_counts file for {cohort}: {e}")
            continue
        
        assert log2_counts.isna().sum().sum() == 0, f"NaN found in RNAseq raw counts matrix of cohort {cohort}"

        # Within-cohort processing
        try:    
            logcpm, logcpm_filt = process_rnaseq_single(log2_counts,
                                                        min_cpm=1,
                                                        min_frac=0.2,
                                                        QC_filter=True)
        except Exception as e:
            logger.exception(f"❌ process_rna_single failed for {cohort}: {e}")
            continue
        
        # Raw log2 counts
        log2_counts = transpose(log2_counts, id_name='sample')
        log2_counts.insert(1, 'project_id', f'TCGA-{cohort}')
        merged_rna_raw.append(log2_counts)     
        
        # RNAseq data full
        logcpm = transpose(logcpm, id_name='sample')
        logcpm.insert(1, 'project_id', f'TCGA-{cohort}')
        logcpm['patient_id'] = logcpm['sample'].apply(lambda x: extract_patient_id(x))
        logcpm = logcpm.rename(columns={'sample':'sample_id'})
        # Drop normal samples
        logcpm = logcpm[~logcpm['sample_id'].str.contains(r'-11[A-Z]$', regex=True)]
        logcpm.to_csv(f_full_outpath, sep=",", index=False)
        logger.info("  ✅ Processed full RNAseq data saved to %s", f_full_outpath)
        merged_rna_logcpm.append(logcpm.set_index("sample_id"))
        
        # RNAseq data filtered 
        logcpm_filt = transpose(logcpm_filt, id_name='sample')
        logcpm_filt.insert(1, 'project_id', f'TCGA-{cohort}')
        logcpm_filt['patient_id'] = logcpm_filt['sample'].apply(lambda x: extract_patient_id(x))
        logcpm_filt = logcpm_filt.rename(columns={'sample':'sample_id'})
        # Drop normal samples
        logcpm_filt = logcpm_filt[~logcpm_filt['sample_id'].str.contains(r'-11[A-Z]$', regex=True)]
        logcpm_filt.to_csv(f_filtered_outpath, sep=",", index=False)
        logger.info("  ✅ Processed & filtered (QC) RNAseq data saved to %s", f_filtered_outpath)
        n_genes_kept = len(logcpm_filt.columns.difference(all_metadata_cols, sort=False).tolist())
        logger.info(f"  ▶▶▶ {logcpm_filt.shape[0]:,} samples | {n_genes_kept:,} genes kept after QC filtering")

        merged_rna_logcpm_filt.append(logcpm_filt.set_index("sample_id"))
        
            
    logger.info("\n▶️ Building pan-cancer (merged) matrices for RNAseq data…")
    if merged_rna_raw:
        merged_rna_df_raw = pd.concat(merged_rna_raw, axis=0, ignore_index=False)
        merged_rna_df_raw = merged_rna_df_raw.dropna(axis=1)
        merged_rna_df_raw.to_csv(OUTPUT_DIR / "03a_master_rnaseq_raw.csv")
        logger.info("  ✅ Merged RAW saved")

    if merged_rna_logcpm:
        merged_rna_logcpm_df = pd.concat(merged_rna_logcpm, axis=0, ignore_index=False)
        merged_rna_logcpm_df = merged_rna_logcpm_df.dropna(axis=1)
        merged_rna_logcpm_df.to_csv(OUTPUT_DIR / "03b_master_rnaseq_logcpm.csv")
        logger.info("  ✅ Merged logcpm saved")

    if merged_rna_logcpm_filt:
        # set intersection across cohorts (only keep genes present in ALL cohorts after QC filtering)
        merged_rna_logcpm_filt_df = pd.concat(merged_rna_logcpm_filt, axis=0, ignore_index=False)       # union of all gene columns → NaNs where missing
        merged_rna_logcpm_filt_df = merged_rna_logcpm_filt_df.dropna(axis=1)                            # keeps only genes present in ALL cohorts

        metadata_cols = ['project_id', 'patient_id']
        genes_cols = merged_rna_logcpm_filt_df.columns.difference(metadata_cols, sort=False).tolist()
        # logger.info(f"  ▶▶▶ DF non-gene columns: {[c for c in merged_rna_logcpm_filt_df.columns.tolist() if c in metadata_cols]}")
        merged_rna_logcpm_filt_df = merged_rna_logcpm_filt_df[metadata_cols + genes_cols]
        # logger.info(f"  ▶▶▶ DF columns: {merged_rna_logcpm_filt_df.columns.tolist()}")
        # Convert ensembl IDs to gene symbols & average duplicates
        res, genes_df, unmatched = gene_ensembl_to_symbols(genes_cols, # only gene cols 
                                                           save=True, 
                                                           filepath=OUTPUT_DIR/"ensembl_to_gene_symbols.csv")
        merged_rna_logcpm_filt_df, dropped = rename_and_collapse(merged_rna_logcpm_filt_df, genes_df, id_cols=2, agg="mean")
        # Save the gene list once for resuse
        genes = [c for c in merged_rna_logcpm_filt_df.columns if c not in ("project_id", "patient_id")]
        pd.Series(genes).to_csv(OUTPUT_DIR / "03c_gene_list.txt", index=False, header=False)
        # logger.info(f"  ▶▶▶ DF columns: {merged_rna_logcpm_filt_df.columns.tolist()}")
        merged_rna_logcpm_filt_df.to_csv(OUTPUT_DIR / "03c_master_rnaseq_logcpm_filt.csv")
        logger.info("  ✅ Merged filt_logcpm saved")

        # NEW: Save comprehensive dataset info for the final filtered logCPM matrix
        save_dataset_info(merged_rna_logcpm_filt_df.reset_index(), 
                          output_path=OUTPUT_DIR / "03c_master_rnaseq_logcpm_filt_info.json",
                          non_gene_cols=all_metadata_cols)
        logger.info("  ✅ Summary info for filt_logcpm saved")

main()

# if __name__ == "__main__":
#     main()