import matplotlib.pyplot as plt
import numpy as np
import torch

def visualize_summary_results(fold_idx, model_path, dataset, video_id, device='cuda'):
    """
    fold_idx: 当前展示的 Fold 编号
    model_path: 对应 fold 的 pth
    video_id: demo ID
    """
    input_dim = dataset[0]["features"].shape[-1]
    model = EmotionGatedModel(input_dim).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    emotion_model = EmotionModel().to(device)
    emotion_model.load_state_dict(torch.load("best_emotion_model.pth", map_location=device))
    emotion_model.eval()

    idx = dataset.video_ids.index(video_id)
    batch = dataset[idx]
    
    f = batch["features"].unsqueeze(0).to(device)
    E_v = batch["E_v"].unsqueeze(0).to(device)
    E_t = batch["E_t"].unsqueeze(0).to(device)
    gt_labels = batch["train_labels"].numpy() # 训练用的平均标签

    with torch.no_grad():
        emotion_scores = emotion_model(E_v, E_t).cpu().numpy().flatten()
        pred_scores = model(f, torch.tensor(emotion_scores).unsqueeze(0).to(device)).cpu().numpy().flatten()
    
    summary = generate_summary(pred_scores, f.cpu().squeeze(0).numpy(), budget_ratio=0.15)
    

    plt.figure(figsize=(15, 8))
    T = len(pred_scores)
    x = np.arange(T)

    # 子图 1: 原始得分与预测得分
    plt.subplot(3, 1, 1)
    plt.plot(x, gt_labels, label='Ground Truth (Avg User)', color='gray', alpha=0.5, linestyle='--')
    plt.plot(x, pred_scores, label='Model Prediction', color='blue', linewidth=2)
    plt.title(f"Video ID: {video_id} - Importance Score (Fold {fold_idx})")
    plt.ylabel("Score")
    plt.legend()
    plt.grid(True, alpha=0.3)

    # 子图 2: 情感门控权重
    plt.subplot(3, 1, 2)
    plt.fill_between(x, 0, emotion_scores, color='orange', alpha=0.3, label='Sentiment Intensity (ASR+Visual)')
    plt.ylabel("Sentiment")
    plt.title("Emotion Gate Activation")
    plt.legend()
    plt.grid(True, alpha=0.3)

    # 子图 3: 最终摘要决策
    plt.subplot(3, 1, 3)
    plt.fill_between(x, 0, summary, color='green', alpha=0.6, label='Selected for Summary')
    plt.ylim(0, 1.2)
    plt.yticks([0, 1], ['Discarded', 'Selected'])
    plt.xlabel("Frame Index / Time")
    plt.title("Final Video Summary Decision (Top 15%)")
    plt.legend()

    plt.tight_layout()
    plt.show()


# visualize_summary_results(fold_idx=0, 
#                          model_path="best_model_fold1.pth", 
#                          dataset=dataset, 
#                          video_id="i3wAGJaaktw")