"""This script: 
a) collects all paths of all wsi embeddings 
b) drops paths of WSI slides of patients without clinical info"""

import sys 
from pathlib import Path
from tqdm import tqdm
import pandas as pd


from dutils import get_logger, extract_patient_id, extract_sample_id

logger = get_logger(filepath='/camel_nki_uu_mount/CAMEL/logs/04_collect_wsi_embeds_paths_logfile.txt', logger='logger')


def parse_wsi_path(p:Path):
    """
    Parse a WSI embed filename.

    Returns dict with:
      - patient_id: TCGA-DV-A4VZ (best-effort)
      - sample_barcode: TCGA-DV-A4VZ-01Z-00-DX1 (left of the first dot)
      - slide_uuid: E724E339-6779-45CC-A938-60F8C490F3D7 (right of the first dot) or None
      - slide_barcode: sample_barcode[.slide_uuid]
      - ext: file extension(s) including dot (e.g. .h5)
    """
    p = Path(p)
    #print(p)
    ext = ''.join(p.suffix)  # can be .h5 or .tar.gz etc
    name = p.name
    # remove extension from name
    name_no_ext = name[:-len(ext)] if ext else name
    

    # split on the first dot: barcode.slide_uuid
    if '.' in name_no_ext:
        barcode, slide_uuid = name_no_ext.split('.', 1)
    else:
        barcode = name_no_ext
        slide_uuid = None

    patient_id = extract_patient_id(barcode)
    sample_id = extract_sample_id(barcode)


    return {
        'patient_id': patient_id,
        'sample_id': sample_id,
        'slide_id': barcode,
        'slide_uuid': slide_uuid,
        'slide_path': str(p.resolve()),
    }


def scan_directory(root:Path, patterns:list=['*.h5'], recursive:bool=True):
    """
    Scan root for files matching patterns (list of glob patterns like ['*.h5', '*.pt'])
    Returns a list of parsed dicts.
    """
    root = Path(root)
    if not root.exists():
        raise FileNotFoundError(f"Root path does not exist: {root}")

    results = []
    if recursive:
        # rglob for each pattern
        for pat in patterns:
            for p in tqdm(root.rglob(pat), desc=f"Scanning {pat}", file=sys.stdout):
                try:
                    results.append(parse_wsi_path(p))
                except Exception as e:
                    print(f"Warning: failed to parse {p}: {e}", file=sys.stderr)
    else:
        for pat in patterns:
            for p in tqdm(root.glob(pat), desc=f"Scanning {pat}", file=sys.stdout):
                try:
                    results.append(parse_wsi_path(p))
                except Exception as e:
                    print(f"Warning: failed to parse {p}: {e}", file=sys.stderr)

    return results



def main(args):

    WSI_EMBEDS_DIR = Path(args.wsi_embeds_dir).resolve()
    OUTPUT_DIR = Path(args.output_dir).resolve()
    clinical_df = pd.read_csv(args.clinical_df)


    if not WSI_EMBEDS_DIR.exists() or not WSI_EMBEDS_DIR.is_dir():
        logger.error(f"ERROR: WSI_EMBEDS_DIR does not exist or is not a directory: {WSI_EMBEDS_DIR}", file=sys.stderr)
        sys.exit(2)

    wsi_paths = scan_directory(WSI_EMBEDS_DIR, 
                               patterns=args.patterns, 
                               recursive=True)
    

    if not wsi_paths:
        raise FileNotFoundError(f"No {args.patterns} files found. Exiting.")

    wsi_paths_df = pd.DataFrame(wsi_paths)
    # Save
    #if (WSI_EMBEDS_DIR).split('/')[1]=='mnt_md0_data':
    if WSI_EMBEDS_DIR.parts[1]=='mnt_md0_data':
        wsi_paths_df.to_csv(OUTPUT_DIR/"04a_master_wsi_paths_NVMe.csv", sep=",", index=False)
    else:
        wsi_paths_df.to_csv(OUTPUT_DIR/"04a_master_wsi_paths.csv", sep=",", index=False)
    logger.info("  ✅ Full WSI paths df saved to %s", args.output_dir)

    logger.info(f'\nwsi_paths_df shape: {wsi_paths_df.shape}')
    logger.info(f'\nN unique:\n{wsi_paths_df.nunique()}')
    
    #-------------------------------------------
    #           MATCH WITH CLINICAL 
    #-------------------------------------------

    # Extract ids from clinical
    clin_meta = clinical_df[['patient_id', 'sample_id', 'project_id']].copy()
    # Add to wsi_paths to get full wsi metadata
    wsi_clin_meta = clin_meta.merge(wsi_paths_df, on='patient_id', how='inner', suffixes=['_clin','_wsi'])
    # Reorder columns
    wsi_clin_meta = wsi_clin_meta[['patient_id', 'sample_id_clin', 'sample_id_wsi', 'slide_id', 'slide_uuid', 'slide_path', 'project_id']]
    wsi_clin_meta = wsi_clin_meta.rename(columns={'sample_id_clin':'sample_id'})
    logger.info(f"N WSI slides w.o. clinical & surv info removed from wsi_paths_df: {len(wsi_paths_df)-len(wsi_clin_meta)}/{len(wsi_paths_df)}")
    logger.info(f"N WSI slides with clinical & surv info kept in 04b_master_wsi_clin_metadata: {len(wsi_clin_meta)}/{len(wsi_paths_df)}")

    # Save
    if WSI_EMBEDS_DIR.parts[1]=='mnt_md0_data':
        wsi_clin_meta.to_csv(OUTPUT_DIR/"04b_master_wsi_clin_metadata_NVMe.csv", sep=",", index=False)
    else:
        wsi_clin_meta.to_csv(OUTPUT_DIR/"04b_master_wsi_clin_metadata.csv", sep=",", index=False)
    
    logger.info(f'\nN unique:\n{wsi_clin_meta.nunique()}')
    logger.info("  ✅ Full WSI metadata saved to %s", args.output_dir)


# if __name__ == "__main__":

#     parser = argparse.ArgumentParser(description="""Colllect all WSI embeddings with specified extension from directory and returns a .csv file 
#                                      with paths and metadata. \n Requires master_clinical_proc_final.csv (run 03_process_rna.py)""")
    
#     parser.add_argument('--wsi_embeds_dir', '-d', dest='wsi_embeds_dir', type=str, default='/mnt_md0_data/frignanese/CAMEL/wsi_embeddings/features_conch_v15', help='Input directory containing WSI embedding files')
#     parser.add_argument('--patterns', '-p', dest='patterns', type=str, default=['*.h5'], help='File extensions patterns to include (.h5)')
#     parser.add_argument('--clinical_df', '-c', dest='clinical_df', type=str, default='/camel_nki_uu_mount/data/xena/processed/02c_master_clinical_proc_final.csv', help='File with clinical info for all cohorts')
#     parser.add_argument('--output_dir', '-o', dest='output_dir', type=str, default='/camel_nki_uu_mount/data/wsi', help='Base output directory for .csv summary file')
#     args = parser.parse_args()

#     main(args)


from types import SimpleNamespace

args = {
    "wsi_embeds_dir": "/mnt_md0_data/frignanese/CAMEL/wsi_embeddings",
    "patterns": ['*.h5'],
    "clinical_df": "/camel_nki_uu_mount/data/xena/processed/02c_master_clinical_proc_final.csv",
    "output_dir": "/camel_nki_uu_mount/data/wsi",
}
args = SimpleNamespace(**args)

main(args)