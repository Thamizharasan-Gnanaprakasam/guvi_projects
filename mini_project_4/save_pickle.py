"""
Module for extracting feature embeddings, fitting NearestNeighbors index,
and saving model weights and metadata into a pickle file.
"""

import os
import pickle
import numpy as np
import torch
from torch.utils.data import DataLoader
from sklearn.neighbors import NearestNeighbors

def save_model_pickle(model, train_data, test_data, categories, idx_to_class, device, pickle_path: str = "model_data.pkl", batch_size: int = 32):
    """
    Extracts L2-normalized feature vectors, builds scikit-learn NearestNeighbors index,
    and pickles the model state, index, and metadata.
    """
    print("\n--- Extracting Feature Vectors & Building Pickle File ---")
    model.eval()

    embeddings = []
    indexed_metadata = []

    for dataset_obj in [train_data, test_data]:
        seq_loader = DataLoader(dataset_obj, shuffle=False, batch_size=batch_size)
        path_idx = 0
        with torch.no_grad():
            for imgs, lbls in seq_loader:
                imgs = imgs.to(device)
                feats = model.extract_features(imgs).cpu().numpy()
                embeddings.append(feats)
                for _ in range(imgs.size(0)):
                    img_path, c_idx = dataset_obj.imgs[path_idx]
                    indexed_metadata.append({
                        "image_path": img_path,
                        "category": idx_to_class[c_idx],
                        "filename": os.path.basename(img_path)
                    })
                    path_idx += 1

    embeddings_matrix = np.vstack(embeddings)
    print(f"Extracted feature matrix shape: {embeddings_matrix.shape}")

    print("Fitting scikit-learn NearestNeighbors Index...")
    nn_index = NearestNeighbors(metric="cosine", algorithm="brute")
    nn_index.fit(embeddings_matrix)

    pickle_data = {
        "model_state": model.state_dict(),
        "nn_index": nn_index,
        "embeddings": embeddings_matrix,
        "metadata": indexed_metadata,
        "categories": categories,
        "label_to_cat": idx_to_class
    }

    with open(pickle_path, "wb") as f:
        pickle.dump(pickle_data, f)

    print(f"✅ Successfully saved model & index to pickle file: '{pickle_path}'")
    return pickle_path
