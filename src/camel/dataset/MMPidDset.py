

import os
import torch
import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset
import h5py
from torch.nn.utils.rnn import pad_sequence

RANDOM_STATE=19




class MultimodalPatientDataset(Dataset):

    def __init__(self,
                 clinical_df,
                 target_df,
                 rna_df,
                 wsi_paths_df,
                 id_col = 'patient_id',
                 cohort_id_col = 'project_id',
                 modalities = ['rna', 'wsi', 'clinical'],
                 random_sampling = False,
                 n_rnd_patches = None,
                 ):
        self._rng = np.random.RandomState(RANDOM_STATE)
        self.clin_df = clinical_df.copy()
        self.target_df = target_df.copy()
        self.rna_df = rna_df.copy()
        self.wsi_paths_df = wsi_paths_df.copy()
        self.modalities = [m.lower() for m in modalities]
        for m in self.modalities:
            if m not in {'rna', 'clinical', 'wsi'}:
                raise ValueError(f"Unsupported modality: {m}")
        self.random_sampling = random_sampling
        self.n_rnd_patches = n_rnd_patches
        # ID Columns
        self.id_col = id_col
        self.cohort_id = cohort_id_col
        # Patients
        self.patients = list(self.clin_df[self.id_col].astype(str).unique()) 
        print(f"Loaded {len(self.patients)} patients")
        

    def __len__(self):
        return len(self.patients)
    

    def __getitem__(self, idx):
        
        # ============ Patient metadata ============
        pid = str(self.patients[idx])   # patient_id
        # project id: get from clinical df (fall back to target df if missing)
        project_id = self.clin_df.iloc[idx][self.cohort_id]
        output = {'patient_id': pid, 'project_id': project_id}

        # ============ Target (survival) ============
        if pid not in self.target_df[self.id_col].values:
            raise KeyError(f"Patient {pid} not found in target dataframe.")
        target_row = self.target_df[self.target_df[self.id_col] == pid]
        if 'OS' not in target_row.columns or 'event' not in target_row.columns:
            raise KeyError("Target dataframe must contain 'OS' and 'event' columns.")
        output['target'] = torch.tensor([float(target_row['OS'].iloc[0]), float(target_row['event'].iloc[0])], dtype=torch.float32).squeeze(0)
        
        # ================== clinical =====================
        if 'clinical' in self.modalities and self.clin_df is not None:
            clin_features = self.clin_df[self.clin_df[self.id_col]==pid].drop(columns=['sample_id', 'project_id', 'patient_id'], errors='ignore')
            output['clinical'] = torch.tensor(clin_features.to_numpy().squeeze(0), dtype=torch.float32)

        # ================== RNA =====================
        if 'rna' in self.modalities:
            output['rna'] = self._get_rna_arrays_for_pid(pid)
                

        # ================== WSI =====================
        if 'wsi' in self.modalities:
            wsi_embeds = self._get_wsi_arrays_for_pid(pid)
            output['wsi'] = [embed for embed, _coords in wsi_embeds]  # list of tensors [P_i x D]
        
        return output


    def _get_rna_arrays_for_pid(self, pid):
        pid_rna_df =  self.rna_df[self.rna_df[self.id_col]==pid].drop(columns={'sample_id', 'project_id', 'patient_id'})

        if pid_rna_df.shape[0] == 0:
            raise ValueError('Patient has no RNA data')
        
        # Randomly pick 1 transcriptomic profile
        
        if self.random_sampling:
            rna_emb = pid_rna_df.sample(n=1, random_state=self._rng).to_numpy(dtype=float).squeeze()
        else:
            # Keep all 
            rna_emb = pid_rna_df.to_numpy(dtype=float)

        return torch.tensor(rna_emb, dtype=torch.float32)
    


    def _get_wsi_arrays_for_pid(self, pid):
        # subset row of corresponding patient
        pid_wsi_df =  self.wsi_paths_df[self.wsi_paths_df[self.id_col].astype(str)==pid]
        if pid_wsi_df.empty:
            raise ValueError(f"Patient {pid} has no WSI data")
        
        pid_wsi_paths = pid_wsi_df['slide_path'].tolist()
       
        # Optional: randomly sample ONE WSI if random_sampling is True
        if self.random_sampling and len(pid_wsi_paths) > 1:
            ix = self._rng.randint(0, len(pid_wsi_paths))
            pid_wsi_paths = [pid_wsi_paths[ix]]
         # Loop over all WSI paths for this patient
        pid_embeds=[]
        for wsi_path in pid_wsi_paths:
            if not isinstance(wsi_path, str) or not os.path.exists(wsi_path):
                #print(f"WSI path missing: {wsi_path}")
                continue
            # torch.load
            wsi_emb = None  # Initialize in each loop
            try:
                loaded = torch.load(wsi_path, map_location='cpu')
                if isinstance(loaded, dict) and 'last_layer_embed' in loaded:
                    wsi_emb = loaded['last_layer_embed']
                elif isinstance(loaded, torch.Tensor):
                    wsi_emb = loaded
                #print(f"Loaded torch embedding from: {wsi_path}")
            except Exception as e1:
                #print(f"torch.load failed for {wsi_path}. Trying h5py... Error: {e1}")
                try:
                    with h5py.File(wsi_path, 'r') as file:
                        wsi_emb = file['features'][:]           #   [1 x P_patches x D_dim]
                        if wsi_emb.ndim == 3 and wsi_emb.shape[0] == 1:
                            wsi_emb = torch.tensor(wsi_emb).squeeze(0)   # → [P_patches, d_dim]
                        coords = file['coords'][:]              # [1 x P_patches x 2]
                        wsi_coords = torch.tensor(coords).squeeze(0)
                        #print(f"Loaded h5py embedding from: {wsi_path}")
                except Exception as e2:
                    #print(f"Error loading WSI embeddings from {wsi_path} using h5py: {e2}")
                    continue  # Skip this WSI if both loading methods fail

            # ========== 🟡 SAMPLE PATCHES  ==========
            if self.n_rnd_patches and wsi_emb.shape[0] > self.n_rnd_patches:
                patch_indices = self._rng.choice(wsi_emb.shape[0], self.n_rnd_patches, replace=False)
                wsi_emb = wsi_emb[patch_indices]

            pid_embeds.append((wsi_emb, wsi_coords))
        
        if not pid_embeds:
            raise ValueError(f"No valid WSI embeddings found for patient {pid}")

        
        return pid_embeds #if not self.random_sampling else pid_embeds[0]








import os
import torch
import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
import h5py
from camel.dataset.MMPidDset import MultimodalPatientDataset

def collate_fn(batch):
    batch = [b for b in batch if b is not None]

    y = torch.stack([b['target'] for b in batch])
    clinical = torch.stack([b['clinical'] for b in batch]) if 'clinical' in batch[0] else None

    # Keep RNA and WSI as lists (variable-length)
    rna_list = [b['rna'] for b in batch]
    wsi_list = [b['wsi'] for b in batch]

    return {
        'patient_id': [b['patient_id'] for b in batch],
        'project_id': [b['project_id'] for b in batch],
        'clinical': clinical,
        'rna': rna_list,
        'wsi': wsi_list,
    }, y

def collate_f(batch):
    batch = [b for b in batch if b is not None]
    first = batch[0]

    y = torch.stack([sample['target'] for sample in batch], dim=0)
    x = {}

    x['patient_id'] = [b['patient_id'] for b in batch]
    x['project_id'] = [b['project_id'] for b in batch]

    if 'clinical' in first and isinstance(first['clinical'], torch.Tensor):
        x['clinical'] = torch.stack([s['clinical'] for s in batch])

    if 'rna' in first and isinstance(first['rna'], torch.Tensor):
        x['rna'] = torch.stack([s['rna'] for s in batch])

    if 'wsi' in first:
        # batch_wsi is list of patients, each patient: list of tensors (WSIs)
        batch_wsi = [s['wsi'] for s in batch]  
        # Flatten to list of tensors, each tensor shape: [num_patches, embed_dim]
        # This assumes multiple WSIs per patient
        wsi_flat = [wsi for patient_wsis in batch_wsi for wsi in patient_wsis]  
        x['wsi'] = wsi_flat  # list of tensors, variable-length per tensor

    return x, y


MASTER_CLINICAL_DIR = '/camel_nki_uu_mount/data/xena/processed/02_master_clinical_proc_final.csv'
MASTER_SURVIVAL_INFO = '/camel_nki_uu_mount/data/xena/processed/master_survival_info.csv'
MASTER_RNA_DIR = '/camel_nki_uu_mount/data/xena/processed/12_master_rnaseq_logcpm_filt.csv'
MASTER_WSI_META_DIR = '/camel_nki_uu_mount/data/wsi/master_wsi_metadata.csv'

clinical_df = pd.read_csv(MASTER_CLINICAL_DIR)
surv_df = pd.read_csv(MASTER_SURVIVAL_INFO)
rna_df = pd.read_csv(MASTER_RNA_DIR)
wsi_meta_df = pd.read_csv(MASTER_WSI_META_DIR)

clinical_cols = ['sample_id', 'patient_id', 'project_id', 'age_at_index', 'stage']
patients_full_df = pd.read_csv('/camel_nki_uu_mount/data/05b_full_patients.csv', index_col=0)
patients_full = patients_full_df['patient_id'].unique().tolist()

# Subset dataframes for desired subset of patients
clinical_df_full = clinical_df[clinical_df['patient_id'].isin(patients_full)].reset_index(drop=True)[clinical_cols]
surv_df_full = surv_df[surv_df['patient_id'].isin(patients_full)].reset_index(drop=True)
rna_df_full = rna_df[rna_df['patient_id'].isin(patients_full)].reset_index(drop=True)
wsi_meta_df_full = wsi_meta_df[wsi_meta_df['patient_id'].isin(patients_full)].reset_index(drop=True)



dset = MultimodalPatientDataset(clinical_df_full, surv_df_full, rna_df_full, wsi_meta_df_full, random_sampling=False, 
                                modalities=['clinical', 'rna', 'wsi'], n_rnd_patches=None)

loader_raw = DataLoader(dset, batch_size=50, shuffle=False, num_workers=4, collate_fn=collate_fn)


for b, (x, y) in enumerate(loader_raw):
    if b == 0:
        print("Patient id:", x["patient_id"])
        print("Clinical shape:", x["clinical"].shape if x["clinical"] is not None else None)
        print("Target shape:", y.shape)
        print("RNA list length:", len(x["rna"]))
        print("WSI list length:", len(x["wsi"]))
        break




