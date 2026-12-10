"""Full representation diagnostics for every (representation, layer): shift_summary + probe + transfer matrix.
Outputs (ana/shift_full/): summary_<rep>__<layer>.csv, probe_<rep>__<layer>.csv, transfer_<rep>__<layer>.csv
"""
import os, sys, warnings
os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
from multiprocessing import Pool
import numpy as np, pandas as pd

C = os.environ.get("SHIFT_ROOT", "/Users/federicarignanese/Desktop/FEDERICA/UNIVERSITA/PHD/PROJECTS/CAMEL/")
sys.path.insert(0, C + "project/src/camel/shift_embeddings")

warnings.filterwarnings("ignore")
import shift_embeddings as se, shift_metrics as sm

SRC = ["TCGA-LIHC", "TCGA-OV", "TCGA-LUSC", "TCGA-CESC", "TCGA-KIRP", "TCGA-STAD", "TCGA-SARC", "TCGA-SKCM", "TCGA-COAD"]
TG = ["TCGA-BLCA", "TCGA-BRCA", "TCGA-HNSC", "TCGA-KIRC", "TCGA-LUAD"]
OUT = "ana/shift_full"; os.makedirs(OUT, exist_ok=True)
E = se.load_embeddings(C + "results/representations/embeddings")
JOBS = [(rep, layer) for rep, e in E.items() for layer in e["emb"] if layer not in ("risk", "rna_hidden")]


def run(job):
    rep, layer = job
    tag = f"{rep.replace('|', '_')}__{layer}"
    if os.path.exists(f"{OUT}/summary_{tag}.csv"):
        return tag
    M = se.to_M(E[rep], layer, SRC, TG)
    Mr = se.to_M(E[rep], "risk", SRC, TG, standardize=False) if "risk" in E[rep]["emb"] else None
    s = sm.shift_summary(M, M_risk=Mr); s.insert(0, "layer", layer); s.insert(0, "rep", rep)
    s["dim"], s["pca_var"] = M["dim_used"], M["pca_var"]
    pr = pd.concat([sm.fewshot_probe(M, t).assign(target=t) for t in TG]); pr.insert(0, "layer", layer); pr.insert(0, "rep", rep)
    tm = sm.transfer_matrix(M)
    pr.to_csv(f"{OUT}/probe_{tag}.csv", index=False); tm.to_csv(f"{OUT}/transfer_{tag}.csv")
    s.to_csv(f"{OUT}/summary_{tag}.csv", index=False)
    print("done", tag, flush=True)
    return tag


if __name__ == "__main__":
    print(len(JOBS), "jobs", flush=True)
    with Pool(7) as p:
        p.map(run, JOBS, chunksize=1)
    pd.concat([pd.read_csv(f"{OUT}/{f}") for f in sorted(os.listdir(OUT)) if f.startswith("summary_")]).to_csv("ana/shift_summary_full.csv", index=False)
    pd.concat([pd.read_csv(f"{OUT}/{f}") for f in sorted(os.listdir(OUT)) if f.startswith("probe_")]).to_csv("ana/probe_full.csv", index=False)
    print("ALL DONE", flush=True)
