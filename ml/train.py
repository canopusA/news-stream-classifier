"""Train three text classifiers on identical stratified splits."""
import argparse
import json
from pathlib import Path
import random
import time
import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.pipeline import Pipeline
from .dataset import CLASSES, download_dataset, split_dataset
from .preprocessing import tokenize, stem_tokens
from .inference import Predictor

NAMES = ('tfidf', 'word2vec', 'distilbert')

def build_tfidf(stemming=False, seed=42):
    return Pipeline([('tfidf', TfidfVectorizer(tokenizer=stem_tokens if stemming else tokenize, token_pattern=None,
                                               lowercase=False, ngram_range=(1, 2), min_df=2, max_features=100000, sublinear_tf=True)),
                     ('classifier', LogisticRegression(C=4, max_iter=500, random_state=seed))])

def train_tfidf(train, val, path, args):
    path.mkdir(parents=True, exist_ok=True)
    scores = {}
    best = None
    for stem in (False, True):
        model = build_tfidf(stem, args.seed).fit(*train)
        key = 'stemming' if stem else 'no_stemming'
        scores[key] = float(f1_score(val[1], model.predict(val[0]), average='macro'))
        print(f'TF-IDF {key}: validation macro F1={scores[key]:.4f}', flush=True)
        if best is None or scores[key] > best[0]:
            best = (scores[key], model, key)
    joblib.dump(best[1], path / 'model.joblib', compress=3)
    return {'stemming_comparison': scores, 'selected': best[2]}

def seed_torch(seed):
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def class_ids(labels):
    return [CLASSES.index(label) for label in labels]

def train_word2vec(train, val, path, args):
    import torch
    from gensim.models import Word2Vec
    from torch.utils.data import DataLoader, TensorDataset
    from .networks import MLP, embed_texts
    seed_torch(args.seed)
    path.mkdir(parents=True, exist_ok=True)
    x, y = train
    vectors = Word2Vec([tokenize(t) for t in x], vector_size=100, window=5, min_count=2, sg=1,
                       workers=1, seed=args.seed, epochs=args.w2v_epochs).wv
    vectors.save(str(path / 'vectors.kv'))
    X = torch.from_numpy(embed_texts(x, vectors))
    Y = torch.tensor(class_ids(y))
    vx = torch.from_numpy(embed_texts(val[0], vectors)).to(args.device)
    model = MLP(vectors.vector_size).to(args.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002)
    loader = DataLoader(TensorDataset(X, Y), batch_size=128, shuffle=True)
    best_score = -1
    history = []
    for epoch in range(args.mlp_epochs):
        model.train()
        for bx, by in loader:
            optimizer.zero_grad()
            loss = torch.nn.functional.cross_entropy(model(bx.to(args.device)), by.to(args.device))
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.inference_mode():
            pred = torch.cat([model(b).argmax(-1).cpu() for b in vx.split(256)]).numpy()
        score = float(f1_score(class_ids(val[1]), pred, average='macro', labels=list(range(4)), zero_division=0))
        history.append(score)
        print(f'Word2Vec+MLP epoch {epoch+1}: validation macro F1={score:.4f}', flush=True)
        if score > best_score:
            best_score = score
            torch.save(model.state_dict(), path / 'mlp.pt')
    return {'validation_f1_by_epoch': history, 'best_epoch': int(np.argmax(history))+1, 'embedding_dim': 100, 'vocabulary_size': len(vectors), 'embedding_method': 'skip-gram mean pooling'}

def train_distilbert(train, val, path, args):
    import torch
    from torch.utils.data import DataLoader
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    seed_torch(args.seed)
    path.mkdir(parents=True, exist_ok=True)
    checkpoint = args.bert_checkpoint
    tokenizer = AutoTokenizer.from_pretrained(checkpoint)
    model = AutoModelForSequenceClassification.from_pretrained(checkpoint, num_labels=4,
             id2label=dict(enumerate(CLASSES)), label2id={c:i for i,c in enumerate(CLASSES)}).to(args.device)
    model.config.news_max_length = args.max_length
    if args.freeze_bert:
        for param in model.base_model.parameters():
            param.requires_grad = False
    def collate(rows):
        texts, labels = zip(*rows)
        enc = tokenizer(list(texts), truncation=True, padding=True, max_length=args.max_length, return_tensors='pt')
        enc['labels'] = torch.tensor(labels)
        return enc
    def loader(split, shuffle):
        return DataLoader(list(zip(split[0], class_ids(split[1]))), batch_size=args.bert_batch_size, shuffle=shuffle, collate_fn=collate)
    train_loader = loader(train, True)
    val_loader = loader(val, False)
    optimizer = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=5e-4 if args.freeze_bert else 2e-5)
    best_score = -1
    history = []
    for epoch in range(args.bert_epochs):
        model.train()
        if args.freeze_bert:
            model.base_model.eval()
        for step, batch in enumerate(train_loader, 1):
            optimizer.zero_grad()
            result = model(**batch.to(args.device))
            result.loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            if step % 50 == 0:
                print(f'DistilBERT epoch {epoch+1} step {step}/{len(train_loader)} loss={result.loss.item():.4f}', flush=True)
        model.eval()
        pred = []
        with torch.inference_mode():
            for batch in val_loader:
                pred.extend(model(**batch.to(args.device)).logits.argmax(-1).cpu().tolist())
        score = float(f1_score(class_ids(val[1]), pred, average='macro', labels=list(range(4)), zero_division=0))
        history.append(score)
        print(f'DistilBERT epoch {epoch+1}: validation macro F1={score:.4f}', flush=True)
        if score > best_score:
            best_score = score
            model.save_pretrained(path, safe_serialization=True)
            tokenizer.save_pretrained(path)
    return {'validation_f1_by_epoch': history, 'best_epoch': int(np.argmax(history))+1, 'checkpoint': checkpoint,
            'encoder_frozen': args.freeze_bert, 'max_length': args.max_length, 'batch_size': args.bert_batch_size}

def evaluate(predictor, split, batch_size=32):
    x, y = split
    predictions = []
    for i in range(0, len(x), batch_size):
        predictions.extend(p['category'] for p in predictor.predict_batch(x[i:i+batch_size]))
    return {'accuracy': float(accuracy_score(y, predictions)), 'macro_f1': float(f1_score(y, predictions, average='macro', labels=list(CLASSES), zero_division=0)),
            'classification_report': classification_report(y, predictions, labels=list(CLASSES), output_dict=True, zero_division=0),
            'confusion_matrix': confusion_matrix(y, predictions, labels=list(CLASSES)).tolist()}

def benchmark(predictor, texts):
    # Same ordered subset and batch sizes for every model. Measure CPU inference only.
    sample = texts[:min(128, len(texts))]
    for _ in range(3):
        predictor.predict(sample[0])
    predictor.predict_batch(sample[:32])
    times = []
    for text in sample:
        start = time.perf_counter()
        predictor.predict(text)
        times.append((time.perf_counter()-start)*1000)
    start = time.perf_counter()
    for i in range(0, len(sample), 32):
        predictor.predict_batch(sample[i:i+32])
    elapsed = time.perf_counter()-start
    return {'sample_size': len(sample), 'batch_size': 32, 'single_mean_ms': float(np.mean(times)),
            'single_p95_ms': float(np.percentile(times, 95)), 'single_news_per_second': len(sample)/(sum(times)/1000),
            'batch_news_per_second': len(sample)/elapsed, 'device': 'cpu'}

def run(args):
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=args.threads):
        return _run(args)

def _run(args):
    import torch
    torch.set_num_threads(args.threads)
    if args.download:
        download_dataset(args.data_dir)
    train, val, test, protocol = split_dataset(args.data_dir, args.limit, args.test_limit, args.seed)
    protocol['threads'] = args.threads
    print(f'Split: train={len(train[0])}, val={len(val[0])}, test={len(test[0])}', flush=True)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = args.output_dir / 'metrics.json'
    metrics = {'protocol': protocol, 'models': {}}
    if metrics_path.exists():
        metrics = json.loads(metrics_path.read_text(encoding='utf-8'))
        if metrics['protocol'] != protocol:
            raise ValueError('Existing metrics use a different split or thread count. Choose a new --output-dir.')
    funcs = {'tfidf': train_tfidf, 'word2vec': train_word2vec, 'distilbert': train_distilbert}
    for name in NAMES if args.model == 'all' else (args.model,):
        print(f'Training {name} ...', flush=True)
        # Invalidate prior metrics before replacing artifacts, so interrupted runs cannot look complete.
        metrics['models'].pop(name, None)
        write_json(metrics_path, metrics)
        start = time.perf_counter()
        details = funcs[name](train, val, args.output_dir / name, args)
        fit_seconds = time.perf_counter()-start
        predictor = Predictor(name, args.output_dir, 'cpu')
        result = {'fit_seconds': fit_seconds, 'training_device': args.device if name != 'tfidf' else 'cpu', 'training': details,
                  'validation': evaluate(predictor, val), 'test': evaluate(predictor, test), 'inference': benchmark(predictor, test[0])}
        metrics['models'][name] = result
        write_json(metrics_path, metrics)
        print(f"{name}: test accuracy={result['test']['accuracy']:.4f}, macro F1={result['test']['macro_f1']:.4f}", flush=True)
        del predictor
    return metrics

def write_json(path, data):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data, indent=2), encoding='utf-8')
    tmp.replace(path)

def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model', choices=(*NAMES, 'all'), default='all')
    p.add_argument('--data-dir', type=Path, default=Path('/data'))
    p.add_argument('--output-dir', type=Path, default=Path('/models/nlp-v2'))
    p.add_argument('--limit', type=int, default=12000, help='0 uses all 120000 train examples; split 80/20')
    p.add_argument('--test-limit', type=int, default=0, help='0 uses all 7600 test examples')
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--threads', type=int, default=4)
    p.add_argument('--skip-download', dest='download', action='store_false')
    p.add_argument('--device', choices=('cpu','cuda'), default='cpu')
    p.add_argument('--w2v-epochs', type=int, default=10)
    p.add_argument('--mlp-epochs', type=int, default=15)
    p.add_argument('--bert-epochs', type=int, default=2)
    p.add_argument('--bert-batch-size', type=int, default=16)
    p.add_argument('--max-length', type=int, default=128)
    p.add_argument('--bert-checkpoint', default='distilbert/distilbert-base-uncased')
    p.add_argument('--freeze-bert', action='store_true', help='train classification head only')
    args = p.parse_args(argv)
    if min(args.threads,args.w2v_epochs,args.mlp_epochs,args.bert_epochs,args.bert_batch_size) < 1 or not 8 <= args.max_length <= 512:
        p.error('epochs, batch size and threads must be positive; max length 8..512')
    return args

if __name__ == '__main__':
    run(parse_args())
