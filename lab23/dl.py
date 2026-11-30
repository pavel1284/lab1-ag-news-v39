"""LAB3: Embedding + Conv1D. Identical batches in RAM and disk-streaming modes."""
import copy
import random
import sqlite3
from collections import Counter

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset, IterableDataset

from lab23.common import TOKEN, batches, metrics, rows


def tokens(text):
    return TOKEN.findall(text.lower())


def make_vocab(path, db_path, limit):
    """Exact counts in disk SQLite; RAM bounded by batch and final vocabulary cap."""
    db_path.unlink(missing_ok=True)
    db = sqlite3.connect(db_path)
    try:
        db.execute('PRAGMA cache_size=-4096')
        db.execute('PRAGMA temp_store=FILE')
        db.execute('CREATE TABLE freq (word TEXT PRIMARY KEY, n INTEGER)')
        for batch in batches(rows(path), 512):
            count = Counter(word for text, _ in batch for word in tokens(text))
            db.executemany('INSERT INTO freq VALUES (?,?) ON CONFLICT(word) DO UPDATE SET n=n+excluded.n',
                           count.items())
        db.commit()
        found = db.execute('SELECT word FROM freq ORDER BY n DESC,word LIMIT ?', (limit-2,))
        return {word: i+2 for i, (word,) in enumerate(found)}
    finally:
        db.close()
        db_path.unlink(missing_ok=True)


def encode(text, vocab, length):
    ids = [vocab.get(word, 1) for word in tokens(text)[:length]]
    return torch.tensor(ids + [0]*(length-len(ids)), dtype=torch.long)


class FullDataset(Dataset):
    def __init__(self, path, vocab, length):
        self.data = list(rows(path))
        self.vocab, self.length = vocab, length

    def __len__(self):
        return len(self.data)

    def __getitem__(self, i):
        text, y = self.data[i]
        return encode(text, self.vocab, self.length), y


class StreamDataset(IterableDataset):
    def __init__(self, path, vocab, length):
        self.path, self.vocab, self.length = path, vocab, length

    def __iter__(self):
        for text, y in rows(self.path):
            yield encode(text, self.vocab, self.length), y


class NewsCNN(nn.Module):
    def __init__(self, vocab_size, embedding_dim, channels, kernel_size):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        self.conv = nn.Conv1d(embedding_dim, channels, kernel_size, padding=kernel_size//2)
        self.head = nn.Linear(channels, 4)

    def forward(self, x):
        z = self.conv(self.embedding(x).transpose(1, 2)).relu()
        z = z.masked_fill((x == 0).unsqueeze(1), -1e4)
        return self.head(z.amax(dim=2))


def new_model(cfg, vocab):
    return NewsCNN(len(vocab)+2, cfg.embedding_dim, cfg.channels, cfg.kernel_size)


def loader(cfg, path, vocab, mode):
    cls = FullDataset if mode == 'full' else StreamDataset
    return DataLoader(cls(path, vocab, cfg.max_length), batch_size=cfg.chunk_size, num_workers=0)


def predict(model, source, device='cpu'):
    model.eval()
    ys, scores = [], []
    with torch.inference_mode():
        for x, y in source:
            ys.append(y.numpy())
            scores.append(model(x.to(device)).cpu().numpy())
    return np.concatenate(ys), np.concatenate(scores)


def train(cfg, work, mode, seeded=True, epochs=None, repeat_volume=1):
    torch.set_num_threads(cfg.threads)
    torch.use_deterministic_algorithms(seeded)
    if seeded:
        random.seed(cfg.seed)
        np.random.seed(cfg.seed)
        torch.manual_seed(cfg.seed)
    else:
        torch.seed()  # entropy: intentionally do not fix the RNG
    vocab = make_vocab(work / 'train.csv', work / 'vocab.sqlite', cfg.vocab_size)
    training = loader(cfg, work / 'train.csv', vocab, mode)
    validation = loader(cfg, work / 'val.csv', vocab, mode)
    model = new_model(cfg, vocab)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.learning_rate)
    criterion = nn.CrossEntropyLoss()
    best_loss, wait, best, history = float('inf'), 0, None, []
    for epoch in range(1, (epochs or cfg.epochs)+1):
        model.train()
        total, n = 0., 0
        for _ in range(repeat_volume):
            for x, y in training:
                optimizer.zero_grad()
                loss = criterion(model(x), y)
                loss.backward()
                optimizer.step()
                total += loss.item()*len(y)
                n += len(y)
        labels, scores = predict(model, validation)
        val_loss = criterion(torch.from_numpy(scores), torch.from_numpy(labels)).item()
        val_metrics = metrics(labels, scores)
        history.append({'epoch': epoch, 'train_loss': total/n, 'val_loss': val_loss,
                        'val_accuracy': val_metrics['accuracy'], 'val_macro_f1': val_metrics['macro_f1']})
        if val_loss < best_loss-cfg.min_delta:
            best_loss, wait, best = val_loss, 0, copy.deepcopy(model.state_dict())
        else:
            wait += 1
            if wait >= cfg.patience:
                break
    model.load_state_dict(best)
    return model, vocab, history


def save_and_check(model, vocab, cfg, path, sample):
    torch.save({'state_dict': model.state_dict(), 'vocab': vocab, 'config': cfg.model_dump(mode='json')}, path)
    checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    loaded = new_model(cfg, checkpoint['vocab'])
    loaded.load_state_dict(checkpoint['state_dict'])
    model.eval()
    loaded.eval()
    with torch.inference_mode():
        torch.testing.assert_close(model(sample), loaded(sample), rtol=0, atol=0)


def parity(model, source, cpu_scores):
    if not torch.cuda.is_available():
        return {'device': 'CUDA', 'status': 'NOT_AVAILABLE', 'max_abs_diff': None, 'tolerance': 1e-5}
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    gpu = copy.deepcopy(model).to('cuda').eval()
    _, gpu_scores = predict(gpu, source, 'cuda')
    delta = float(np.max(np.abs(cpu_scores-gpu_scores)))
    return {'device': torch.cuda.get_device_name(), 'status': 'PASS' if delta <= 1e-5 else 'FAIL',
            'max_abs_diff': delta, 'tolerance': 1e-5}
