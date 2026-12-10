import numpy as np
import pandas as pd
import torch
import os
import h5py

"""Adapter modules to load raw data from storage for different modalities. Can be passed to datasets."""

# dataset/adapters.py
# ---------------------------------------------------------------------------
# Process-wide cache: the master RNA CSV (~7k samples x ~13k genes) is parsed ONCE
# per Python process, in the MAIN process, as a contiguous float32 array.
# DataLoader workers (fork start method on Linux) inherit it copy-on-write, so they
# never re-read the CSV. Every RNAAdapter(filepath) shares the same arrays.
# ---------------------------------------------------------------------------
_RNA_CACHE = {}   # filepath -> (features: torch.FloatTensor [N, G], row_of: dict sample_id -> int, gene_names: list)


def _load_rna_matrix(filepath):
    if filepath in _RNA_CACHE:
        return _RNA_CACHE[filepath]
    df = pd.read_csv(filepath)
    if 'sample_id' in df.columns:
        df = df.set_index('sample_id')
    elif df.index.name != 'sample_id':
        raise ValueError("RNAAdapter: CSV must have a 'sample_id' column or index.")
    drop_cols = [c for c in ['patient_id', 'project_id'] if c in df.columns]
    feats = df.drop(columns=drop_cols)
    X = torch.from_numpy(np.ascontiguousarray(feats.to_numpy(dtype=np.float32)))
    row_of = {str(sid): i for i, sid in enumerate(feats.index)}
    _RNA_CACHE[filepath] = (X, row_of, list(feats.columns))
    del df, feats
    return _RNA_CACHE[filepath]


class RNAAdapter:
    """Adapter to load RNA features from a master CSV file based on sample_id.

    The CSV is loaded eagerly (in the constructing process) and cached at module level,
    so building many datasets/DataLoaders does not trigger repeated CSV parsing.
    """
    def __init__(self, filepath):
        self.filepath = filepath
        self._X, self._row_of, self.gene_names = _load_rna_matrix(filepath)

    def __getstate__(self):
        # Under the 'spawn' start method, pickle only the path; the worker reloads via the cache.
        # Under 'fork' (Linux default) this is never called and the arrays are inherited.
        return {'filepath': self.filepath}

    def __setstate__(self, state):
        self.__init__(state['filepath'])

    def load(self, sample_id):
        i = self._row_of.get(str(sample_id))
        if i is None:
            raise KeyError(f"RNAAdapter: sample_id '{sample_id}' not found in RNA table.")
        return self._X[i].clone()          # small [G] copy; collate then batches it


# dataset/adapters.py
class WSIAdapter:
    """Adapter to load WSI slide/patch-level features (embeddings) from stored files based on slide_id."""
    def __init__(self, filepath):
        self.filepath = filepath    # path to master WSI metadata/paths table
        self._data = None
    
    def _ensure_loaded(self):
        if self._data is not None:
            return
        df = pd.read_csv(self.filepath)
        if 'slide_id' in df.columns:
            df = df.set_index('slide_id')
        elif df.index.name != 'slide_id':
            raise ValueError("WSIAdapter: CSV must have a 'slide_id' column or index.")
        if 'slide_path' not in df.columns:
            raise ValueError("WSIAdapter: CSV must include a 'slide_path' column.")
        self._data = df

    

    def load_slide(self, slide_id, return_coords=False):
        self._ensure_loaded()
        
        if slide_id not in self._data.index:
            raise KeyError(f"WSIAdapter: slide_id '{slide_id}' not found.")
        
        slide_path = self._data.loc[slide_id, 'slide_path']
        # Check if valid path and exists
        if not isinstance(slide_path, str) or not os.path.exists(slide_path):
            raise ValueError(f"Slide path misformatted or not existing: {slide_path}")
        
        features=None
        coords=None
        try:
            loaded = torch.load(slide_path, map_location='cpu')
            if isinstance(loaded, dict) and 'last_layer_embed' in loaded:
                features = loaded['last_layer_embed']
            elif isinstance(loaded, torch.Tensor):
                features = loaded
        except Exception as e1:
            try:
                with h5py.File(slide_path, 'r') as file:
                    features = file['features'][:]           #   [1 x P_patches x D_dim]
                    if features.ndim == 3 and features.shape[0] == 1:
                        features = torch.tensor(features).squeeze(0)   # → [P_patches, d_dim]
                    coords = file['coords'][:]                       # [1 x P_patches x 2]
                    coords = torch.tensor(coords).squeeze(0)     # [P_patches x 2]
                    #print(f"Loaded h5py embedding from: {wsi_path}")
            except Exception as e2:
                #print(f"Error loading WSI embeddings from {wsi_path} using h5py: {e2}")
                raise ValueError(f"WSI slide file extension not supported! {e2}")  # Skip this WSI if both loading methods fail
        
        if features is None:
            raise ValueError(f"WSIAdapter: No features found in {slide_path}")
        
        if not isinstance(features, torch.Tensor):
            features = torch.as_tensor(features)

        # Ensure dtype/device consistency
        features = features.to(dtype=torch.float32, device='cpu')
        if coords is not None and not isinstance(coords, torch.Tensor):
            coords = torch.as_tensor(coords)
        if coords is not None:
            coords = coords.to(dtype=torch.float32, device='cpu')

        if return_coords:
            return features, coords
        else:
            return features
