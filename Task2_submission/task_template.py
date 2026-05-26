import os
import sys
import requests
from pathlib import Path
import torch
import torch.nn as nn
from torchvision import datasets, transforms
import torch.nn.functional as F
from torchvision.models import resnet18
from safetensors.torch import load_file
import pandas as pd
from tqdm import tqdm
import json
import math
import warnings


# --------------------------------
# LOADING A MODEL (EXAMPLE: TARGET MODEL)
# --------------------------------

def make_model():
    model = resnet18(weights=None)
    model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
    model.maxpool = nn.Identity()
    model.fc = nn.Linear(model.fc.in_features, 100)
    return model

checkpoint_path = "/home/atml_team013/tml2/tml26_task2/target_model/weights.safetensors"  # Replace with your model checkpoint path 
train_idx_file = "/home/atml_team013/tml2/tml26_task2/target_model/train_main_idx.json"
suspect_models_dir = "/home/atml_team013/tml2/tml26_task2/suspect_models"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

state_dict = load_file(checkpoint_path, device="cpu")

model = make_model() 
model.load_state_dict(state_dict, strict=True)
model.eval()
model.to(DEVICE)
print("\nTarget Model is loaded.")

transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5071, 0.4867, 0.4408),
                         (0.2675, 0.2565, 0.2761)),
])

print("\nLoading the CIFAR-100 Dataset.")

data_root = "/home/atml_team013/tml2/tml26_task2/cifar100"  # Replace with your CIFAR-100 dataset path, or where it should be downloaded


train_dataset = datasets.CIFAR100(root=data_root, train=True, download=True, transform=transform)

test_dataset = datasets.CIFAR100(root=data_root,train=False,download= True,transform=transform)

with open(train_idx_file,"r") as f:
  train_indices = json.load(f)

train_data_subset = torch.utils.data.Subset(train_dataset,train_indices)

query_dataset = torch.utils.data.ConcatDataset([train_data_subset,test_dataset])

query_data_loader = torch.utils.data.DataLoader(query_dataset,batch_size=64,shuffle=False,num_workers=2)

print(f"\nTraining Data: {len(train_data_subset)}")
print(f"\nTest Data: {len(test_dataset)}")
print(f"\nTotal Query Dataset: {len(query_dataset)}")


x, y = test_dataset[0]  # Example: get the first image and label

with torch.no_grad():
    logits = model(x.unsqueeze(0).to(DEVICE))
print("True label:", y)
print("Logits shape:", logits.shape)  # Should be [1, 100] for CIFAR-100
print("Logits:", logits)


# Target Model Predictions

print("Predictions for target model computing now.")

target_predictions = []

with torch.no_grad():
  for images, _ in query_data_loader:
    images = images.to(DEVICE)
    preds = model(images).argmax(dim=1).cpu()
    target_predictions.append(preds)

target_predictions = torch.cat(target_predictions)


print("Predictions of Target Model Done.")

target_probs_cache = []

with torch.no_grad():
  for images, _ in query_data_loader:
    images = images.to(DEVICE)

    target_probs = F.softmax(model(images),dim=1).cpu()
    target_probs_cache.append(target_probs)

print("Target probability cache completed.")

# Behavioural / Prediction similarity

@torch.no_grad()
def prediction_similarity(suspect_model):
  suspect_model.eval()
  suspect_model.to(DEVICE)

  same_preds = 0
  total = 0
  start_idx = 0

  for images, _ in query_data_loader:
    images = images.to(DEVICE)

    suspect_preds = suspect_model(images).argmax(dim=1).cpu()

    batch_size = images.size(0)

    target_preds = target_predictions[start_idx:start_idx + batch_size]


    same_preds += (target_preds == suspect_preds).sum().item()
    total += batch_size
    start_idx += batch_size

  suspect_model.cpu()
  return same_preds / total

# Weight Similarity

@torch.no_grad()
def weight_similarity(target_model,suspect_model):
  
  similarity = []
  similarity_sorted = []

  target_model_params = dict(target_model.named_parameters())
  suspect_model_params = dict(suspect_model.named_parameters())
  
  for name, target_param in target_model_params.items():
   
    suspect_param = suspect_model_params[name]

    flatten_target = target_param.detach().cpu().float().flatten()
    flatten_suspect = suspect_param.detach().cpu().float().flatten()

    cosine_similarity = F.cosine_similarity(flatten_target.unsqueeze(0),flatten_suspect.unsqueeze(0)).item()
    similarity.append(cosine_similarity)

    target_sorted = flatten_target.sort().values
    suspect_sorted = flatten_suspect.sort().values

    sorted_cosine_similarity = F.cosine_similarity(target_sorted.unsqueeze(0),suspect_sorted.unsqueeze(0)).item()
    similarity_sorted.append(sorted_cosine_similarity)

  if not similarity:
    return 0.0
  
  similarity_scores = (sum(similarity) / len(similarity) + 1.0) / 2.0
  sorted_similarity_scores = (sum(similarity_sorted) / len(similarity_sorted) + 1.0) / 2.0

  return max(similarity_scores,sorted_similarity_scores)

# Calculate KL-Divergence between output probability distribution of Target model and output probability distribution of Suspect Model.
@torch.no_grad()
def KL_divergence(suspect_model):
  suspect_model.eval()
  suspect_model.to(DEVICE)

  total_kl = 0.0
  nbatches = 0

  for images, _ in query_data_loader:
    images = images.to(DEVICE)

    target_probs = target_probs_cache[nbatches].to(DEVICE)
    suspect_log_probs = F.log_softmax(suspect_model(images),dim=1)

    kl_value = F.kl_div(suspect_log_probs,target_probs,reduction="batchmean").item()
    total_kl += kl_value
    nbatches += 1

  suspect_model.cpu()

  kl_average = total_kl / nbatches
  kl_similarity_score = math.exp(-kl_average)

  return kl_similarity_score

  # Calculating the prediction similarity and weight similarity for the 360 suspect models

subset_ids = []
confidence_scores = []

for sid in tqdm(range(360)):

  path = f"{suspect_models_dir}/suspect_{sid:03d}.safetensors" 

  try:
    suspect_state = load_file(path,device="cpu")
    suspect_model = make_model()
    suspect_model.load_state_dict(suspect_state, strict=True)
    suspect_model.eval()

    prediction_sim = prediction_similarity(suspect_model)
    weight_sim = weight_similarity(model,suspect_model)
    kl_sim = KL_divergence(suspect_model)


    score = max(prediction_sim,weight_sim,kl_sim)

    subset_ids.append(sid)
    confidence_scores.append(round(score,2))
    del suspect_model
    if DEVICE == "cuda":
        torch.cuda.empty_cache()
  except Exception as e:
    warnings.warn(f"Could not load suspect {sid:03d}: {e}")
    subset_ids.append(sid)
    confidence_scores.append(0.0)
    continue


# # --------------------------------
# # SUBMISSION FORMAT
# # --------------------------------

"""
The submission must be a .csv file with the following format:

-"id": ID of the subset (from 0 to 359)
-"score": Stealing confidence score for each model (float)
"""

# Example Submission:

# subset_ids = list(range(360))  
# confidence_scores = torch.rand(len(subset_ids)).tolist()

submission_df = pd.DataFrame({
    "id": subset_ids,
    "score": confidence_scores
})
submission_df.to_csv("/home/atml_team013/tml2/tml26_task2/submission.csv", index=None)
 
print("\nReady to submit.")