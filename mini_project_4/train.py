"""
Training module containing only the model training logic.
"""

import torch
import torch.nn as nn

def train_model(model, train_loader, criterion, optimizer, device, epochs: int = 1):
    """
    Trains the ResNet-50 model on the train DataLoader for the specified epochs.
    """
    print(f"\n--- Training ResNet-50 Model ({epochs} Epochs) ---")
    model.train()
    
    total_samples = len(train_loader.dataset)
    for epoch in range(1, epochs + 1):
        running_loss = 0.0
        for imgs, lbls in train_loader:
            imgs, lbls = imgs.to(device), lbls.to(device)
            optimizer.zero_grad()
            outputs = model(imgs)
            loss = criterion(outputs, lbls)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * imgs.size(0)

        epoch_loss = running_loss / total_samples
        print(f"Epoch [{epoch}/{epochs}] | Loss: {epoch_loss:.4f}")

    return model
