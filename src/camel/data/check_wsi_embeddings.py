"""
Pre-flight check: are the WSI embedding files of the index present on THIS node?

The embeddings live on a node-local disk (/mnt/md0 -> /mnt_md0_data), copied per node by
scripts/04a_copy_wsirna_md0*.sh, so a node with an incomplete copy fails mid-run on the first
missing slide. Run this on the node (inside the container) before submitting experiments:

    python -m camel.data.check_wsi_embeddings \
        --index /camel_nki_uu_mount/data/full_slid_table_surv_class.csv \
        --paths /camel_nki_uu_mount/data/wsi/04b_master_wsi_clin_metadata_NVMe.csv \
        --source_dirs /tcga_embeddings/BRCA-OV-KIRK-HNSC-LUAD/trident_processed/20x_512px_0px_overlap/features_conch_v15 \
                      /tcga_embeddings/SARC-LUSC-SKCM-COAD-BLCA-PRAD-STAD-LIHC-KIRP-CESC/trident_processed/20x_512px_0px_overlap/features_conch_v15 \
        --out missing_wsi_$(hostname).csv

Exit code 0 = complete copy, 1 = files missing (listed in --out, with whether each one exists in a
source dir, i.e. can simply be re-copied).
"""
import argparse
import os
import socket
import sys
from pathlib import Path
from typing import Iterable, Optional, Sequence

import pandas as pd


def find_missing_wsi(slide_ids: Iterable[str], paths_csv: str) -> pd.DataFrame:
    """Return the slides (of `slide_ids`) whose embedding path is absent from the paths table or not on disk."""
    paths = pd.read_csv(paths_csv)
    paths = (paths.set_index("slide_id") if "slide_id" in paths.columns else paths)["slide_path"]
    paths = paths[~paths.index.duplicated()]
    p = paths.reindex(pd.Index(pd.unique(pd.Series(list(slide_ids)))))
    rows = [{"slide_id": s, "slide_path": path,
             "reason": "not in paths table" if not isinstance(path, str) else "file not found"}
            for s, path in p.items() if not isinstance(path, str) or not os.path.exists(path)]
    return pd.DataFrame(rows, columns=["slide_id", "slide_path", "reason"])


def _in_sources(path, source_dirs: Sequence[str]) -> Optional[str]:
    name = Path(path).name if isinstance(path, str) else None
    return next((str(Path(d) / name) for d in source_dirs if name and (Path(d) / name).exists()), None)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--index", required=True, help="slide index CSV used by the experiments (data.slid_index_path)")
    ap.add_argument("--paths", required=True, help="WSI paths table (data.wsi.master_paths_df)")
    ap.add_argument("--cohorts", nargs="*", default=None, help="only check these project_ids (default: all)")
    ap.add_argument("--source_dirs", nargs="*", default=[], help="shared folders with the original .h5 files")
    ap.add_argument("--out", default=f"missing_wsi_{socket.gethostname()}.csv")
    args = ap.parse_args(argv)

    index = pd.read_csv(args.index, index_col=0)
    if args.cohorts:
        index = index[index["project_id"].isin(args.cohorts)]
    missing = find_missing_wsi(index["slide_id"], args.paths)
    n_total = index["slide_id"].nunique()
    if missing.empty:
        print(f"[{socket.gethostname()}] OK: all {n_total} WSI embedding files present.")
        return 0

    missing = missing.merge(index[["slide_id", "patient_id", "project_id"]].drop_duplicates("slide_id"), on="slide_id")
    missing["source_copy"] = [_in_sources(p, args.source_dirs) for p in missing["slide_path"]]
    missing.to_csv(args.out, index=False)
    print(f"[{socket.gethostname()}] {len(missing)}/{n_total} WSI embedding files missing -> {args.out}")
    print(missing.groupby("project_id").size().rename("n_missing").to_string())
    if args.source_dirs:
        n_copy = missing["source_copy"].notna().sum()
        print(f"{n_copy} can be re-copied from the source dirs; {len(missing) - n_copy} are absent there too "
              f"(features never extracted).")
    return 1


if __name__ == "__main__":
    sys.exit(main())
