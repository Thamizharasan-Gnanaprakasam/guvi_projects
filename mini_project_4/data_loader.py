"""
Data loading module for loading train and test ImageFolder datasets and DataLoaders.
"""

import os
import shutil
from torchvision import transforms, datasets
from torch.utils.data import DataLoader

DATASET_DIR = "dataset"
DATA_SETS_DIR = "./data_sets"
TRAIN_DIR = os.path.join(DATA_SETS_DIR, "train")
TEST_DIR = os.path.join(DATA_SETS_DIR, "test")
BATCH_SIZE = 32
SAMPLES_PER_CATEGORY = 100

def prepare_data_sets():
    """Ensures ./data_sets/train and ./data_sets/test folders are populated."""
    if os.path.exists(TRAIN_DIR) and os.path.exists(TEST_DIR):
        return

    print("[DataLoader] Creating ./data_sets/train and ./data_sets/test folders...")
    os.makedirs(TRAIN_DIR, exist_ok=True)
    os.makedirs(TEST_DIR, exist_ok=True)

    if not os.path.exists(DATASET_DIR):
        return

    for cat in sorted(os.listdir(DATASET_DIR)):
        cat_src = os.path.join(DATASET_DIR, cat)
        if not os.path.isdir(cat_src) or cat.startswith("."):
            continue

        cat_train = os.path.join(TRAIN_DIR, cat)
        cat_test = os.path.join(TEST_DIR, cat)
        os.makedirs(cat_train, exist_ok=True)
        os.makedirs(cat_test, exist_ok=True)

        imgs = sorted([f for f in os.listdir(cat_src) if f.lower().endswith((".jpg", ".jpeg", ".png", ".webp"))])
        if SAMPLES_PER_CATEGORY is not None and SAMPLES_PER_CATEGORY > 0:
            imgs = imgs[:SAMPLES_PER_CATEGORY]

        split_idx = int(len(imgs) * 0.8)
        for f in imgs[:split_idx]:
            shutil.copy(os.path.join(cat_src, f), os.path.join(cat_train, f))
        for f in imgs[split_idx:]:
            shutil.copy(os.path.join(cat_src, f), os.path.join(cat_test, f))

def get_data_loaders(batch_size: int = BATCH_SIZE):
    """
    Loads train and test data using torchvision ImageFolder and returns DataLoaders and category metadata.
    """
    prepare_data_sets()

    train_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    test_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    train_data = datasets.ImageFolder(root=TRAIN_DIR, transform=train_transform)
    test_data = datasets.ImageFolder(root=TEST_DIR, transform=test_transform)

    train_loader = DataLoader(train_data, shuffle=True, batch_size=batch_size)
    test_loader = DataLoader(test_data, shuffle=False, batch_size=batch_size)

    categories = train_data.classes
    class_to_idx = train_data.class_to_idx
    idx_to_class = {v: k for k, v in class_to_idx.items()}

    return train_data, test_data, train_loader, test_loader, categories, idx_to_class
