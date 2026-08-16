"""
Simple FastAPI Server using the ResNet-50 Pickle File for Image Recommendation.
"""

import io
import pickle
import torch
from torchvision import transforms
from fastapi import FastAPI, File, UploadFile, Query, HTTPException
from PIL import Image

from device_selection import DEVICE
from model import ResNet50Model

app = FastAPI(title="Image Recommendation API")

# Load model data from pickle file
with open("model_data.pkl", "rb") as f:
    data = pickle.load(f)

categories = data["categories"]
metadata = data["metadata"]
nn_index = data["nn_index"]

resnet_model = ResNet50Model(num_classes=len(categories), pretrained=False).to(DEVICE)
resnet_model.load_state_dict(data["model_state"])
resnet_model.eval()

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

@app.get("/")
def home():
    return {"message": "ResNet-50 Image Search API is running"}

@app.post("/recommend")
async def recommend(file: UploadFile = File(...), top_k: int = Query(default=5, ge=1, le=20)):
    try:
        contents = await file.read()
        img = Image.open(io.BytesIO(contents)).convert("RGB")
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Invalid image file: {e}")

    # Process query image with ResNet-50
    img_tensor = transform(img).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        query_emb = resnet_model.extract_features(img_tensor).cpu().numpy()
        logits = resnet_model(img_tensor)
        pred_cat = categories[torch.argmax(logits, dim=1).item()]

    # Search nearest neighbors using scikit-learn model from pickle
    distances, indices = nn_index.kneighbors(query_emb, n_neighbors=min(top_k, len(metadata)))

    results = []
    for rank, (dist, idx) in enumerate(zip(distances[0], indices[0]), start=1):
        item = dict(metadata[idx])
        item["similarity_score"] = round(max(0.0, min(100.0, (1.0 - float(dist)) * 100.0)), 2)
        item["rank"] = rank
        results.append(item)

    return {
        "status": "success",
        "predicted_category": pred_cat,
        "results": results
    }
