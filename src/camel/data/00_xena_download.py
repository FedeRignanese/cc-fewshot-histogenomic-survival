"""
This script downloads and unzips data files for the TCGA <cancer> cohort from the UCSC Xena data hub.

The data files are:
1. Clinical data: TCGA-<cancer>.clinical.tsv.gz
3. Gene expression (RNAseq) data: TCGA-<cancer>.RNAseq.tsv.gz

The script:
1. Creates a directory named 'xena_TCGA_data' to store the downloaded files.
2. Downloads each file from the specified URLs.
3. Unzips the downloaded .gz files.
4. Deletes the original .gz files after extraction.

The data can be accessed and explored using the UCSC Xena Browser at the following link:
https://xenabrowser.net

# Usage example
python CAMEL/code/data/00_xena_download.py --cohorts BLCA LUAD --output_dir xena_downloads --modalities clinical RNAseq --verbose 2

"""

import os
import urllib.request
import gzip
import shutil
import pathlib as plb
import argparse
from dutils import get_logger


logger = get_logger(filepath='/camel_nki_uu_mount/CAMEL/experiments/logs/exp_log.txt', logger='logger')

# Base host used to build URLs (example uses GDC S3 hub style used earlier)
DEFAULT_BASE = "https://gdc-hub.s3.us-east-1.amazonaws.com/download"
# default filename patterns (COHORT placeholder replaced by cohort string)
DEFAULT_PATTERNS = {
    "clinical": "TCGA-{COHORT}.clinical.tsv.gz",
    "RNAseq": "TCGA-{COHORT}.star_counts.tsv.gz"
}

def download_and_unzip(url, output_dir):
    filename = url.split("/")[-1]
    gz_path = os.path.join(output_dir, filename)
    output_path = gz_path.replace(".gz", "")
    
    logger.info(f"Downloading {filename}...")
    urllib.request.urlretrieve(url, gz_path)
    logger.info(f"Downloaded {filename} to {gz_path}")
    
    logger.info(f"Unzipping {filename}...")
    with gzip.open(gz_path, 'rb') as f_in:
        with open(output_path, 'wb') as f_out:
            shutil.copyfileobj(f_in, f_out)
    logger.info(f"Unzipped to {output_path}")
    
    os.remove(gz_path)
    logger.info(f"Removed {gz_path}")


def main():
    parser = argparse.ArgumentParser(description="Download and unzip TCGA data from UCSC Xena")
    parser.add_argument('--cohorts', '-c', dest='cohorts', type=str, nargs='+', required=False, default=['BRCA','OV','KIRC','HNSC','LUAD'], help='Cancer cohort short codes (e.g., BLCA for Bladder Cancer)')
    parser.add_argument('--output_dir', '-o', dest='output_dir', type=str, default='/camel_nki_uu_mount/data/xena/raw', help='Base output directory')
    parser.add_argument('--modalities', '-m', dest='modalities', type=str, nargs='+', default=['clinical', 'RNAseq'], help='Data modalities to download (e.g., clinical, RNAseq)')
    parser.add_argument('--verbose', '-v', action='count', default=0) 
    args = parser.parse_args()

    # logging / verbosity
    if args.verbose >= 2:
        level = "DEBUG"
    elif args.verbose == 1:
        level = "INFO"
    else:
        level = "WARNING"
    # minimal logging via print
    logger.info(f"[INFO] verbosity={args.verbose} log_level={level}")
    
    for c in args.cohorts:
        logger.info(f"[INFO] Processing cohort: {c}")
        cohort_output_dir = plb.Path(f"{args.output_dir}/TCGA_{c.upper()}")
        plb.Path.mkdir(cohort_output_dir, parents=True, exist_ok=True)

        urls = []
        for mod in args.modalities:
            if mod in DEFAULT_PATTERNS:
                filename = DEFAULT_PATTERNS[mod].replace("{COHORT}", c)
                url = f"{DEFAULT_BASE}/{filename}"
                urls.append(url)
            else:
                logger.info(f"[WARNING] Unknown modality '{mod}' - skipping")
        
        if not urls:
            logger.info(f"[WARNING] No valid URLs for cohort '{c}' - skipping")
            continue
    
        try:
            for url in urls:
                download_and_unzip(url, cohort_output_dir)
            logger.info(f"All files from {c} cohort downloaded and unzipped successfully.")
        except Exception as e:
            logger.info(f"An error occurred: {e}")



if __name__ == "__main__":

    main()


