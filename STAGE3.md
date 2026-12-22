# Stage 3 v2 — Three NLP approaches

Install this ZIP **into the existing project root** (where `docker-compose.yml` lives). It replaces the original stage 3 implementation if already extracted. It does not contain `.env`, the base Compose file, the producer or existing data/models. New artifacts live under `models/nlp-v2/` so old artifacts are untouched.

## Run on Windows (PowerShell)

```powershell
Expand-Archive -Path "$HOME\Downloads\news-stream-classifier-stage3-v2-addon.zip" -DestinationPath . -Force
Test-Path .\docker-compose.stage3.yml
docker compose -f docker-compose.yml -f docker-compose.stage3.yml build trainer
```

The image installs CPU PyTorch and pinned Python libraries. The initial build, AG News download and Hugging Face model download require Internet access. The two CSVs are reused when present. The HF cache is stored in `data/hf-cache`.

Train the models separately to see progress and keep completed results if a later run fails:

```powershell
docker compose -f docker-compose.yml -f docker-compose.stage3.yml run --rm trainer --model tfidf
docker compose -f docker-compose.yml -f docker-compose.stage3.yml run --rm trainer --model word2vec
docker compose -f docker-compose.yml -f docker-compose.stage3.yml run --rm trainer --model distilbert --freeze-bert
```

This last command uses a frozen pretrained encoder and trains the classification head, a CPU-friendly starting point. For full fine-tuning, omit `--freeze-bert`. Full fine-tuning on CPU can be computationally expensive. The Docker image is CPU-only. GPU training would require a separate CUDA-enabled environment.

Alternatively run all three in one command:

```powershell
docker compose -f docker-compose.yml -f docker-compose.stage3.yml run --rm trainer --model all --freeze-bert
```

By default every model uses the same stratified sample of 12,000 original training examples (9,600 train, 2,400 validation), and the complete 7,600-example official test set. Use `--limit 0` for all 120,000 original training examples; use `--test-limit 1000` for a smaller common test subset. For a quick smoke experiment use `--limit 400 --test-limit 400 --bert-epochs 1 --mlp-epochs 2 --w2v-epochs 2 --output-dir /models/smoke` for all three. Smoke results are not final research results. All runs in one output directory must have the same dataset hashes, seed, split sizes and thread setting. To change the protocol, use another `--output-dir`, such as `/models/full`.

## Methods

- TF-IDF + Logistic Regression: tokenization, unigram/bigram features, comparison with/without Snowball stemming on validation Macro F1. The selected pipeline is saved as-is, trained only on the train split.
- Word2Vec + MLP: 100-dimensional skip-gram embeddings fitted only on train, mean pooling over known words (zero vector if none), 128-hidden-unit PyTorch MLP, best epoch selected on validation Macro F1.
- DistilBERT: pretrained `distilbert/distilbert-base-uncased`, WordPiece tokenizer, max 128 tokens by default, four-class head, cross-entropy, best epoch selected on validation Macro F1. No stemming. The encoder can be frozen or fully fine-tuned.

The official test set is never used to fit parameters or select epochs. Do not select training hyperparameters based on test results. Confidence is maximum predicted probability, not a guarantee of calibration. All models use class order World, Sports, Business, Sci/Tech.

## Results

```powershell
Get-ChildItem .\models\nlp-v2 -Recurse
Get-Content .\models\nlp-v2\metrics.json
```

`metrics.json` contains split fingerprints, validation/test Accuracy and Macro F1, per-class precision/recall/F1, confusion matrices, fitting time, and CPU single-message latency (mean/p95) and batched throughput measured on the same first 128 test examples (or fewer if the subset is smaller). The inference benchmark is not Kafka throughput; measure that later end-to-end. Use the same computer, container configuration, thread count and batch sizes when comparing. Avoid running multiple training jobs simultaneously in the same output directory.

Model artifacts:
- `tfidf/model.joblib`
- `word2vec/vectors.kv`, `word2vec/mlp.pt` (and any Gensim sidecar files)
- `distilbert/` tokenizer, config, safetensors weights
- `metrics.json`

Future Consumer integration uses `from ml.inference import Predictor; p = Predictor('tfidf', '/models/nlp-v2'); p.predict(text)`; supported model names are `tfidf`, `word2vec`, `distilbert`. `predict_batch(list_of_texts)` is also available. Model selection is not yet wired to Kafka, and memory/consumer lag/end-to-end latency are future stage measurements.

## Tests

From the project root in a Python environment with the requirements and PyTorch installed: `python -m unittest discover -s tests -p test_training.py -v`. The DistilBERT test creates a tiny local checkpoint, not a real pretrained model; it skips if Transformers is unavailable. No quality metrics should be inferred from these synthetic fixtures. For source documentation see https://huggingface.co/docs/transformers/v4.52.4/en/model_doc/distilbert and https://radimrehurek.com/gensim/models/word2vec.html.
