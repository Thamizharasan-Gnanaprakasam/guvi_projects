"""
Main execution script orchestrating data loading, model training, evaluation, and pickle saving.
"""

import torch
import torch.nn as nn

from device_selection import DEVICE
from data_loader import get_data_loaders
from model import ResNet50Model
from train import train_model
from evaluate import evaluate_model
from save_pickle import save_model_pickle

def main():
    print("================================================================")
    print(" 🛍️  VISUAL PRODUCT SIMILARITY PIPELINE (MAIN EXECUTION)")
    print("================================================================")

    # 1. Device Selection
    print(f"Selected Device: {DEVICE}")

    # 2. Get Train and Test Data & DataLoaders
    train_data, test_data, train_loader, test_loader, categories, idx_to_class = get_data_loaders(batch_size=32)
    print(f"Train samples: {len(train_data)} | Test samples: {len(test_data)}")

    # 3. Instantiate ResNet-50 Model
    num_classes = len(categories)
    resnet_model = ResNet50Model(num_classes=num_classes, pretrained=True).to(DEVICE)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(resnet_model.parameters(), lr=1e-4)

    # 4. Train Model
    trained_model = train_model(
        model=resnet_model,
        train_loader=train_loader,
        criterion=criterion,
        optimizer=optimizer,
        device=DEVICE,
        epochs=1
    )

    # 5. Evaluate Model
    evaluate_model(
        model=trained_model,
        test_loader=test_loader,
        criterion=criterion,
        device=DEVICE
    )

    # 6. Save Model and Required Data to Pickle File
    save_model_pickle(
        model=trained_model,
        train_data=train_data,
        test_data=test_data,
        categories=categories,
        idx_to_class=idx_to_class,
        device=DEVICE,
        pickle_path="model_data.pkl"
    )

    print("\n🎉 Pipeline Execution Completed Successfully!")

if __name__ == "__main__":
    main()
