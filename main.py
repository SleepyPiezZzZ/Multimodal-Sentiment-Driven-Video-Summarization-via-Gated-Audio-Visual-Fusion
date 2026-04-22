import torch
import torch.nn as nn
import numpy as np
import json
from pathlib import Path
from torch.utils.data import DataLoader, Subset
from sklearn.model_selection import KFold
from scipy.stats import spearmanr
from dataset import *
from model import *

class Config:
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    BASE_DIR = Path(__file__).resolve().parent
    FEATURE_DIR = BASE_DIR / "data/features"
    EMOTION_DIR = BASE_DIR / "data/emotions"
    ANNOTATION_PATH = BASE_DIR / "data/annotations/processed.json"

    NUM_EPOCHS = 80
    PATIENCE = 15
    LEARNING_RATE = 1e-4
    
    BUDGET_RATIO = 0.15
    SHOT_SIZE = 5
    MARGIN = 0.1

def temporal_segmentation(features, shot_size=Config.SHOT_SIZE):
    T = len(features)
    return [(i, min(i+shot_size, T)) for i in range(0, T, shot_size)]

def compute_shot_scores(pred, shots):
    """
    pred: [T]
    shots: [(s,e),...]
    """
    shot_scores = []
    shot_lengths = []

    for s, e in shots:
        shot_scores.append(pred[s:e].mean())
        shot_lengths.append(e - s)

    return np.array(shot_scores), np.array(shot_lengths)

def knapsack(scores, lengths, max_length):
    """
    0/1 knapsack
    """
    n = len(scores)
    dp = np.zeros((n+1, max_length+1))

    for i in range(1, n+1):
        for w in range(max_length+1):
            if lengths[i-1] <= w:
                dp[i][w] = max(
                    dp[i-1][w],
                    dp[i-1][w - lengths[i-1]] + scores[i-1]
                )
            else:
                dp[i][w] = dp[i-1][w]

    # backtrack
    res = []
    w = max_length
    for i in range(n, 0, -1):
        if dp[i][w] != dp[i-1][w]:
            res.append(i-1)
            w -= lengths[i-1]

    return res[::-1]

def generate_summary(pred, features, budget_ratio=0.15):
    """
    pred: [T]
    features: [T, D]
    """
    T = len(pred)

    # segmentation
    shots = temporal_segmentation(features)

    # shot score
    shot_scores, shot_lengths = compute_shot_scores(pred, shots)

    # budget
    max_len = int(T * budget_ratio)

    # knapsack
    selected = knapsack(shot_scores, shot_lengths, max_len)

    # build summary
    summary = np.zeros(T)

    for idx in selected:
        s, e = shots[idx]
        summary[s:e] = 1

    return summary

def fscore(pred_summary, gt_summary):
    """
    pred_summary: [T] binary
    gt_summary:   [T] binary
    """
    pred = pred_summary.astype(bool)
    gt = gt_summary.astype(bool)

    overlap = (pred & gt).sum()

    if pred.sum() == 0 or gt.sum() == 0:
        return 0.0

    precision = overlap / pred.sum()
    recall = overlap / gt.sum()

    if precision + recall == 0:
        return 0.0

    return 2 * precision * recall / (precision + recall)

def debug_one_video(model, emotion_model, dataset, idx=0):
    model.eval()

    sample = dataset[idx]

    f = sample["features"].unsqueeze(0).to(device)
    E_v = sample["E_v"].unsqueeze(0).to(device)
    E_t = sample["E_t"].unsqueeze(0).to(device)
    gt = sample["gt_score"].numpy()

    with torch.no_grad():
        Emotion = emotion_model(E_v, E_t)
        pred = model(f, Emotion)

    pred_np = pred.cpu().numpy().flatten()
    feat_np = f.cpu().numpy().squeeze(0)

    shots = temporal_segmentation(feat_np)
    pred_summary = generate_summary(pred_np, feat_np)

    print("Num shots:", len(shots))
    print("Pred std:", pred_np.std())
    print("Pred ratio:", pred_summary.mean())

def compute_tvsum_fscore(pred_summary, user_labels):
    """
    pred_summary: [T]
    user_labels: [num_users, T]
    """
    T = pred_summary.shape[0]
    budget = int(0.15 * T)

    f_scores = []

    for u in range(user_labels.shape[0]):
        gt = user_labels[u]

        idx = np.argsort(gt)[::-1][:budget]
        gt_summary = np.zeros(T)
        gt_summary[idx] = 1

        f = fscore(pred_summary, gt_summary)
        f_scores.append(f)

    return max(f_scores)

# Evaluation
def evaluate(model, emotion_model, loader):
    model.eval()
    f_scores = []
    spearmans = []
    with torch.no_grad():
        for batch in loader:
            f = batch["features"].to(Config.DEVICE)
            E_v = batch["E_v"].to(Config.DEVICE)
            E_t = batch["E_t"].to(Config.DEVICE)
            gt = batch["train_labels"].to(Config.DEVICE)
            user_labels = batch["user_labels"].cpu().numpy()

            if f.dim() == 2:
                f, E_v, E_t, gt = f.unsqueeze(0), E_v.unsqueeze(0), E_t.unsqueeze(0), gt.unsqueeze(0)

            Emotion = emotion_model(E_v, E_t)
            pred = model(f, Emotion)
            pred_np = pred.cpu().numpy().flatten()
            feat_np = f.cpu().numpy().squeeze(0)

            pred_summary = generate_summary(pred_np, feat_np)
            f1 = compute_tvsum_fscore(pred_summary, user_labels[0])
            f_scores.append(f1)

            gt_np = gt.cpu().numpy().flatten()
            rho, _ = spearmanr(pred_np, gt_np)
            if not np.isnan(rho):
                spearmans.append(rho)
    return np.mean(f_scores), np.mean(spearmans)


def ranking_loss(pred, gt, margin=Config.MARGIN):
    if pred.dim() == 2:
        pred, gt = pred.squeeze(0), gt.squeeze(0)
    pred_diff = pred.unsqueeze(1) - pred.unsqueeze(0)
    gt_diff = gt.unsqueeze(1) - gt.unsqueeze(0)
    mask = (gt_diff > 0).float()
    loss = torch.nn.functional.relu(margin - pred_diff) * mask
    return loss.sum() / (mask.sum() + 1e-6)

def train_one_fold(dataset, train_idx, val_idx, test_idx, fold):
    train_loader = DataLoader(Subset(dataset, train_idx), batch_size=1, shuffle=True)
    val_loader = DataLoader(Subset(dataset, val_idx), batch_size=1)
    test_loader = DataLoader(Subset(dataset, test_idx), batch_size=1)

    emotion_model = EmotionModel().to(Config.DEVICE)
    emotion_model.load_state_dict(torch.load("best_emotion_model.pth", map_location=Config.DEVICE))
    emotion_model.eval()

    input_dim = dataset[0]["features"].shape[-1]
    model = EmotionGatedModel(input_dim).to(Config.DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=Config.LEARNING_RATE)
    criterion = nn.MSELoss()

    best_score = -1
    counter = 0
    save_path = f"best_model_fold{fold}.pth"

    for epoch in range(Config.NUM_EPOCHS):
        model.train()
        total_loss = 0
        for batch in train_loader:
            f = batch["features"].to(Config.DEVICE)
            E_v = batch["E_v"].to(Config.DEVICE)
            E_t = batch["E_t"].to(Config.DEVICE)
            gt = batch["train_labels"].to(Config.DEVICE)

            if f.dim() == 2:
                f, E_v, E_t, gt = f.unsqueeze(0), E_v.unsqueeze(0), E_t.unsqueeze(0), gt.unsqueeze(0)

            with torch.no_grad():
                Emotion = emotion_model(E_v, E_t)

            pred = model(f, Emotion)
            pred_flat, gt_flat = pred.view(-1), gt.view(-1)

            loss = criterion(pred_flat, gt_flat) + \
                   0.5 * ranking_loss(pred_flat, gt_flat) + \
                   0.1 * torch.mean(torch.abs(pred[:, 1:] - pred[:, :-1]))

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += loss.item()

        val_f, val_s = evaluate(model, emotion_model, val_loader)
        print(f"[Fold {fold}] Epoch {epoch:03d} | Loss {total_loss:.4f} | F {val_f:.4f} | S {val_s:.4f}")

        if val_f > best_score:
            best_score, counter = val_f, 0
            torch.save(model.state_dict(), save_path)
            print("Saved Best Model")
        else:
            counter += 1
        
        if counter >= Config.PATIENCE:
            print("Early Stop")
            break

    model.load_state_dict(torch.load(save_path))
    test_f, test_s = evaluate(model, emotion_model, test_loader)
    print(f"[Fold {fold}] TEST F-score: {test_f:.4f}, Spearman: {test_s:.4f}")
    return test_f, test_s

def main():
    dataset = TVSumDataset(Config.FEATURE_DIR, Config.EMOTION_DIR, Config.ANNOTATION_PATH)
    kf = KFold(n_splits=3, shuffle=True, random_state=42)
    all_f, all_s = [], []

    for fold, (trainval_idx, test_idx) in enumerate(kf.split(range(len(dataset)))):
        trainval_idx = np.array(trainval_idx)
        split = int(0.8 * len(trainval_idx))
        f, s = train_one_fold(dataset, trainval_idx[:split], trainval_idx[split:], test_idx, fold)
        all_f.append(f)
        all_s.append(s)

    print(f"\n===== FINAL RESULTS =====\nMean F-score: {np.mean(all_f):.4f}\nMean Spearman: {np.mean(all_s):.4f}")

if __name__ == "__main__":
    main()