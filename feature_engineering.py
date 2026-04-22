import os
import cv2
import json
import torch
import numpy as np
import whisper
from tqdm import tqdm
from torchvision import models, transforms
from emotion.text_emotion import get_text_emotion
from emotion.visual_emotion import get_visual_emotion

class Config:
    VIDEO_DIR = "data/videos"
    SAVE_DIR_FEAT = "data/features"
    SAVE_DIR_ASR = "data/asr"
    SAVE_DIR_EMO = "data/emotions"
    ANNOTATION_PATH = "data/annotations/ydata-tvsum50-anno.tsv"
    PROCESSED_ANNO_PATH = "data/annotations/processed.json"
    FPS = 2
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class VisualFeatureExtractor:
    def __init__(self):
        model = models.resnet50(pretrained=True)
        self.model = torch.nn.Sequential(*list(model.children())[:-1])
        self.model.eval().to(Config.DEVICE)
        self.transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
        ])

    def run(self, video_path):
        cap = cv2.VideoCapture(video_path)
        original_fps = cap.get(cv2.CAP_PROP_FPS)
        interval = int(original_fps // Config.FPS)
        
        features = []
        frame_idx = 0
        success, frame = cap.read()

        while success:
            if frame_idx % interval == 0:
                img = self.transform(frame).unsqueeze(0).to(Config.DEVICE)
                with torch.no_grad():
                    feat = self.model(img).squeeze().cpu().numpy()
                features.append(feat)
            success, frame = cap.read()
            frame_idx += 1
        
        cap.release()
        return np.array(features)

def align_text_to_frames(asr_segments, T, fps=2):
    text_per_frame = []
    for t in range(T):
        time_sec = t / fps
        txt = ""
        for seg in asr_segments:
            if seg["start"] <= time_sec <= seg["end"]:
                txt = seg["text"]
                break
        text_per_frame.append(txt)
    return text_per_frame

def process_annotations(tsv_path, feature_dir, save_path):
    raw_data = {}
    with open(tsv_path, "r") as f:
        for line in f:
            parts = line.strip().split("\t")
            if len(parts) < 3: continue
            vid, scores_str = parts[0], parts[2]
            scores = [int(x) for x in scores_str.split(",")] 
            if vid not in raw_data: raw_data[vid] = []
            raw_data[vid].append(scores)

    processed = {}
    for vid, anno in raw_data.items():
        feat_path = os.path.join(feature_dir, f"{vid}.npy")
        if not os.path.exists(feat_path): continue
        
        features = np.load(feat_path)
        T = len(features)
        avg_score = np.array(anno).mean(axis=0)
        
        avg_score = (avg_score - avg_score.min()) / (avg_score.max() - avg_score.min() + 1e-6)
        
        if len(avg_score) != T:
            avg_score = np.interp(
                np.linspace(0, len(avg_score)-1, T),
                np.arange(len(avg_score)),
                avg_score
            )
        processed[vid] = avg_score.tolist()

    with open(save_path, "w") as f:
        json.dump(processed, f)

def main():
    for d in [Config.SAVE_DIR_FEAT, Config.SAVE_DIR_ASR, Config.SAVE_DIR_EMO]:
        os.makedirs(d, exist_ok=True)

    visual_extractor = VisualFeatureExtractor()
    asr_model = whisper.load_model("base")
    
    video_files = [f for f in os.listdir(Config.VIDEO_DIR) if f.endswith(".mp4")]
    all_asr_results = {}

    for video_file in tqdm(video_files, desc="Overall Processing"):
        vid_id = video_file.split(".")[0] 
        video_path = os.path.join(Config.VIDEO_DIR, video_file)

        # 提取 ResNet 视觉特征
        feats = visual_extractor.run(video_path)
        np.save(os.path.join(Config.SAVE_DIR_FEAT, f"{vid_id}.npy"), feats)

        # ASR 语音识别
        asr_result = asr_model.transcribe(video_path)
        segments = [{"start": s["start"], "end": s["end"], "text": s["text"]} 
                    for s in asr_result["segments"]] 
        
        with open(os.path.join(Config.SAVE_DIR_ASR, f"{vid_id}.json"), "w") as f:
            json.dump(segments, f)
        all_asr_results[vid_id] = segments

        # 情感特征提取 (FER + BERT)
        E_v = get_visual_emotion(video_path)
        text_list = align_text_to_frames(segments, len(E_v), Config.FPS)
        E_t = get_text_emotion(text_list) 

        np.save(os.path.join(Config.SAVE_DIR_EMO, f"{vid_id}_Ev.npy"), E_v.numpy())
        np.save(os.path.join(Config.SAVE_DIR_EMO, f"{vid_id}_Et.npy"), E_t.numpy())

    print("Processing annotations...")
    process_annotations(Config.ANNOTATION_PATH, Config.SAVE_DIR_FEAT, Config.PROCESSED_ANNO_PATH)
    
    # 汇总 ASR
    with open(os.path.join(Config.SAVE_DIR_ASR, "all_asr.json"), "w") as f:
        json.dump(all_asr_results, f)

if __name__ == "__main__":
    main()