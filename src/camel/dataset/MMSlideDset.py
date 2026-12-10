

# Implement a datset class provided with slide_id/sample_id level dataframe, with indexes and metadata.
# Use modality-specifc adapters to load raw data from their storage directory


# dataset/MMOSlideSet.py
import torch
from torch.utils.data import Dataset


class MMSlideDset(Dataset):
    """Multi-modal dataset for matched WSI slides and RNA samples.
    Uses adapters to load raw data from storage on-the-fly."""
    def __init__(self, index_df, rna_adapter=None, wsi_adapter=None, use_modalities=("rna","wsi"), task="survival", label_col="pathway_label"):
        
        self.df = index_df.reset_index(drop=True)
        # Adapters to read modalities from where raw data is stored
        self.rna_adapter = rna_adapter
        self.wsi_adapter = wsi_adapter
        self.use_modalities = set(use_modalities)
        self._input_dims = None
        self.task = task
        self.label_col = label_col

    def __len__(self): 
        return len(self.df) # number of matched slides-rna samples

    def __getitem__(self, idx):
        row = self.df.iloc[idx] # slide idx
        slid = row.slide_id
        sid = row.sample_id
        pid = row.patient_id

        x = {}
        # ================== RNA =====================
        if "rna" in self.use_modalities and int(row['rna'])==1:     # fixed
            x["rna"] = self.rna_adapter.load(sid)  
    
        # ================== WSI =====================
        if "wsi" in self.use_modalities and int(row['wsi'])==1:     # fixed
            x["wsi"] = self.wsi_adapter.load_slide(slid, return_coords=False)  # features or read-on-the-fly
        
        # ============ Target (survival vs classification) ============
        if self.task == "classification":
            # y[:, 0] = class label, y[:, 1] = 0 (unused, keeps tensor shape consistent)
            y = torch.tensor([float(row[self.label_col]), 0.0])
        else:
            y = torch.tensor([row.time, row.event])
        
        # ============ Slide metadata ============
        meta = {"slide_id": slid, "sample_id": sid,
                "patient_id": pid, "project_id": row.project_id}
        
        return x, y, meta
    
    @torch.no_grad()
    def get_input_dims(self):
        # return cached result
        if self._input_dims is not None:
            return self._input_dims

        # get first non-missing sample
        for i in range(len(self)):
            x, _, _ = self[i]
            if len(x) > 0:  # found something valid
                dims = {}
                for k, v in x.items():
                    if isinstance(v, torch.Tensor):
                        # assume [N, D] for WSI patch features
                        # or [D] for RNA vector
                        if v.ndim == 1:
                            dims[k] = v.shape[0]
                        elif v.ndim >= 2:
                            dims[k] = v.shape[-1]  # feature dimension
                        else:
                            raise RuntimeError(f"Unexpected tensor shape {v.shape} for modality {k}")
                    else:
                        raise RuntimeError(f"Unsupported type {type(v)} for modality {k}")
                self._input_dims = dims
                return dims
        
        raise RuntimeError("No valid samples found to infer input dimensions.")




# EXAMPLE USAGE
# rna_adapter = RNAAdapter(MASTER_RNA_DIR)
# wsi_adapter = WSIAdapter(MASTER_WSI_META_DIR)

# dset = MMSlideDset(full_slid_df, rna_adapter, wsi_adapter)