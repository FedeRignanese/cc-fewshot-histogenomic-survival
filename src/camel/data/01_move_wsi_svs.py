import sys 
from pathlib import Path
import shutil
from utils.helpers import get_logger
import argparse

"""
Flatten WSI directory tree.

This script moves all `.svs` files from subdirectories of RAW_DIR
into the parent directory, and then deletes all subdirectories.

After running, RAW_DIR will contain only `.svs` files in the root.

"""
logger = get_logger(filepath='/camel_nki_uu_mount/CAMEL/experiments/logs/exp_log.txt', logger='logger')

def verify_no_subdirs(raw_dir: Path, logger) -> None:
    """Assert that no subdirectories remain in RAW_DIR."""
    if any(sub.is_dir() for sub in raw_dir.iterdir()):
        msg = f"There are other subfolders in the ROOT_DIR {raw_dir}"
        logger.error(msg)
        raise AssertionError(msg)
    else:
        logger.info("No subdirectories remain in RAW_DIR. Flattening completed successfully.")




def main():
    parser = argparse.ArgumentParser(description="Move all wsi .svs files contained in subfolders in parent directory")
    parser.add_argument('--wsi_dir', '-d', dest='wsi_dir', type=str, default='/mnt_md0_data/frignanese/CAMEL/wsi/BRCA_OV_KIRC_HNSC_LUAD/raw', help='Input directory containing subfolders containing wsi files. Deafult: /mnt_md0_data/frignanese/CAMEL/wsi/BRCA_OV_KIRC_HNSC_LUAD/raw')
    parser.add_argument('--patterns', '-p', dest='patterns', type=str, default='*.svs', help='File extensions patterns to include (.svs)')
    args = parser.parse_args()
    
    # Directory containing subfolders containing raw .svs WSI image data
    RAW_DIR = Path(args.wsi_dir).resolve()

    if not RAW_DIR.exists() or not RAW_DIR.is_dir():
        logger.error(f"ERROR: RAW_DIR does not exist or is not a directory: {RAW_DIR}", file=sys.stderr)
        sys.exit(2)

    logger.info(f"Moving all .svs files from subdir to parent dir ({RAW_DIR})")
    subdirs = RAW_DIR.iterdir()
    for dir in subdirs:
        if dir.is_dir():
            for f in dir.rglob(args.patterns):
                dest = RAW_DIR/f.name
                try:
                    shutil.move(str(f), str(dest))
                    logger.info(f"Moved {f} -> {dest}")
                except Exception as e:
                    logger.error(f"Failed to move {f} -> {dest}: {e}")
            try:    
                shutil.rmtree(dir)
                print(f"Deleted folder {dir}")
            except Exception as e:
                logger.error(f"Failed to delete folder {dir}: {e}")
            
    verify_no_subdirs(RAW_DIR, logger)


         