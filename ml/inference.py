"""Common inference interface for the future Kafka consumer."""
from pathlib import Path
import joblib
import numpy as np
from .dataset import CLASSES

class Predictor:
    def __init__(self, name, model_dir, device='cpu'):
        self.name = name
        path = Path(model_dir) / name
        self.device = device
        if name == 'tfidf':
            self.model = joblib.load(path / 'model.joblib')
        elif name == 'word2vec':
            import torch
            from gensim.models import KeyedVectors
            from .networks import MLP
            self.vectors = KeyedVectors.load(str(path / 'vectors.kv'))
            self.model = MLP(self.vectors.vector_size).to(device)
            self.model.load_state_dict(torch.load(path / 'mlp.pt', map_location=device, weights_only=True))
            self.model.eval()
        elif name == 'distilbert':
            from transformers import AutoModelForSequenceClassification, AutoTokenizer
            self.tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
            self.model = AutoModelForSequenceClassification.from_pretrained(path, local_files_only=True).to(device).eval()
            self.max_length = int(self.model.config.news_max_length)
        else:
            raise ValueError(f'Unknown model: {name}')

    def probabilities(self, texts):
        if not texts:
            return np.empty((0, len(CLASSES)))
        if self.name == 'tfidf':
            p = self.model.predict_proba(texts)
            return p[:, [list(self.model.classes_).index(c) for c in CLASSES]]
        import torch
        with torch.inference_mode():
            if self.name == 'word2vec':
                from .networks import embed_texts
                logits = self.model(torch.from_numpy(embed_texts(texts, self.vectors)).to(self.device))
            else:
                inputs = self.tokenizer(texts, padding=True, truncation=True, max_length=self.max_length, return_tensors='pt')
                logits = self.model(**inputs.to(self.device)).logits
            return torch.softmax(logits, dim=-1).cpu().numpy()

    def predict_batch(self, texts):
        return [{'category': CLASSES[int(p.argmax())], 'confidence': float(p.max())} for p in self.probabilities(texts)]

    def predict(self, text):
        return self.predict_batch([text])[0]
