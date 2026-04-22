import os
import json
import random
import numpy as np
from torch.utils.data import Dataset, DataLoader

class TVSumDataset(Dataset):
    def __init__(self, feature_dir, emotion_dir, annotation_path, use_subset=True):
        self.feature_dir = feature_dir
        self.emotion_dir = emotion_dir

        with open(annotation_path) as f:
            self.annotations = json.load(f)

        # 如果开启 use_subset，则加载筛选后的视频 ID 列表
        if use_subset and os.path.exists("high_sentiment_vids.json"):
            with open("high_sentiment_vids.json", "r") as f:
                self.video_ids = json.load(f)
        else:
            self.video_ids = list(self.annotations.keys())

    def __len__(self):
        return len(self.video_ids)

    def __getitem__(self, idx):
        vid = self.video_ids[idx]

        features = torch.tensor(
            np.load(f"{self.feature_dir}/{vid}.npy"),
            dtype=torch.float32
        )

        E_v = torch.tensor(
            np.load(f"{self.emotion_dir}/{vid}_Ev.npy"),
            dtype=torch.float32
        )

        E_t = torch.tensor(
            np.load(f"{self.emotion_dir}/{vid}_Et.npy"),
            dtype=torch.float32
        )

        train_labels = torch.tensor(
            self.annotations[vid]["train_labels"],
            dtype=torch.float32
        )

        user_labels = torch.tensor(
            self.annotations[vid]["user_labels"],
            dtype=torch.float32
        )  # [num_users, T]

        return {
            "features": features,
            "E_v": E_v,
            "E_t": E_t,
            "train_labels": train_labels,
            "user_labels": user_labels,
            "vid": vid
        }