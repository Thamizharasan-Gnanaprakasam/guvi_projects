"""
Evaluation module containing only the model evaluation logic.
"""

import torch
import torch.nn as nn

def evaluate_model(model, test_loader, criterion, device):
    """
    Evaluates the ResNet-50 model on the test DataLoader and prints accuracy.
    """
    print("\n--- Evaluating ResNet-50 Model ---")
    model.eval()
    correct = 0
    total_loss = 0.0
    total_samples = len(test_loader.dataset)

    with torch.no_grad():
        for imgs, lbls in test_loader:
            imgs, lbls = imgs.to(device), lbls.to(device)
            outputs = model(imgs)
            loss = criterion(outputs, lbls)
            total_loss += loss.item() * imgs.size(0)
            
            _, preds = torch.max(outputs, 1)
            correct += (preds == lbls).sum().item()

    accuracy = (correct / total_samples) * 100
    avg_loss = total_loss / total_samples
    print(f"Test Loss: {avg_loss:.4f} | Test Accuracy: {accuracy:.2f}% ({correct}/{total_samples})")
    
    return accuracy, avg_loss
