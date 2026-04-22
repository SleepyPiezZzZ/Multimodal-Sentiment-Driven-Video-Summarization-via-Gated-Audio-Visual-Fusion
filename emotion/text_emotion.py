from transformers import pipeline
import torch

sentiment_pipeline = pipeline(
    "sentiment-analysis",
    model="distilbert-base-uncased-finetuned-sst-2-english"
)

def get_text_emotion(text_list):
    scores = []

    for t in text_list:
        if len(t) == 0:
            scores.append(0.0)
            continue

        result = sentiment_pipeline(t[:512])[0]

        # 转成 [-1,1]
        score = result["score"]
        if result["label"] == "NEGATIVE":
            score = -score

        scores.append(score)

    return torch.tensor(scores, dtype=torch.float32)