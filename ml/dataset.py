"""AG News CSV loading and deterministic stratified splits."""
import csv
import hashlib
from pathlib import Path
from urllib.request import urlopen
from sklearn.model_selection import train_test_split

LABELS = {1: 'World', 2: 'Sports', 3: 'Business', 4: 'Sci/Tech'}
BASE_URL = 'https://raw.githubusercontent.com/mhjabreel/CharCnn_Keras/master/data/ag_news_csv/'
FILES = {
    'train.csv': (120000, '76a0a2d2f92b286371fe4d4044640910a04a803fdd2538e0f3f29a5c6f6b672e'),
    'test.csv': (7600, '521465c2428ed7f02f8d6db6ffdd4b5447c1c701962353eb2c40d548c3c85699'),
}


def load_csv(path):
    texts, labels = [], []
    with Path(path).open(encoding='utf-8-sig', newline='') as f:
        for n, row in enumerate(csv.reader(f), 1):
            if not row:
                continue
            if n == 1 and row[0].strip().lower() in {'class index', 'class', 'label'}:
                continue
            if len(row) != 3:
                raise ValueError(f'{path}:{n}: expected 3 columns')
            try:
                label = LABELS[int(row[0])]
            except (ValueError, KeyError) as exc:
                raise ValueError(f'{path}:{n}: invalid class') from exc
            text = ' '.join(s.strip() for s in row[1:] if s.strip())
            if not text:
                raise ValueError(f'{path}:{n}: empty text')
            texts.append(text)
            labels.append(label)
    if set(labels) != set(LABELS.values()):
        raise ValueError(f'{path}: all four classes are required')
    return texts, labels


def download_dataset(data_dir):
    data_dir.mkdir(parents=True, exist_ok=True)
    for name, (expected_count, expected_hash) in FILES.items():
        path = data_dir / name
        if not path.exists():
            print(f'Downloading {name} ...', flush=True)
            tmp = path.with_suffix('.download')
            try:
                with urlopen(BASE_URL + name, timeout=90) as response, tmp.open('wb') as f:
                    while chunk := response.read(1024 * 1024):
                        f.write(chunk)
                if hashlib.sha256(tmp.read_bytes()).hexdigest() != expected_hash:
                    raise ValueError(f'{name}: SHA256 mismatch')
                tmp.replace(path)
            finally:
                tmp.unlink(missing_ok=True)
        texts, _ = load_csv(path)
        if len(texts) != expected_count:
            raise ValueError(f'{name}: expected {expected_count} rows, got {len(texts)}')
        print(f'{name}: {len(texts)} rows ready', flush=True)



CLASSES = tuple(LABELS.values())

def split_dataset(data_dir, limit=12000, test_limit=0, seed=42):
    x, y = load_csv(data_dir / 'train.csv')
    tx, ty = load_csv(data_dir / 'test.csv')
    def subset(x, y, n):
        if n == 0 or n == len(x):
            return x, y
        if not 40 <= n <= len(x):
            raise ValueError('limit must be 0 or 40..dataset size')
        x, _, y, _ = train_test_split(x, y, train_size=n, random_state=seed, stratify=y)
        return x, y
    x, y = subset(x, y, limit)
    tx, ty = subset(tx, ty, test_limit)
    tr, va, yl, yv = train_test_split(x, y, test_size=0.2, random_state=seed, stratify=y)
    protocol = {'seed': seed, 'train_rows': len(tr), 'validation_rows': len(va), 'test_rows': len(tx),
                'train_sha256': hashlib.sha256((data_dir / 'train.csv').read_bytes()).hexdigest(),
                'test_sha256': hashlib.sha256((data_dir / 'test.csv').read_bytes()).hexdigest(),
                'limit': limit, 'test_limit': test_limit, 'labels': list(CLASSES)}
    return (tr, yl), (va, yv), (tx, ty), protocol
