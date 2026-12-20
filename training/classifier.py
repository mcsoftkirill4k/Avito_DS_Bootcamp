from .common import *
import torch
import train as base
from argparse import Namespace
from transformers import AutoTokenizer

torch.manual_seed(42)
NUMBER = {"context": 4, "focus": 5, "large": 6}[OUT.name]
if NUMBER == 6:
    base.MODEL = "ai-forever/ruRoberta-large"
    base.REVISION = "main"
tokenizer = AutoTokenizer.from_pretrained(base.MODEL, revision=base.REVISION)
args = Namespace(
    output=OUT, epochs=4 if NUMBER == 4 else 2, batch_size=2 if NUMBER == 6 else 8
)
tokens, _, labels, ids, spans = base.prepare(
    fit + rows, tokenizer, 512 if NUMBER == 4 else 256
)
n = np.searchsorted(ids, len(fit))
keep = np.isin(ids[:n], np.unique(ids[:n][labels[:n]])) | np.array(
    [fit[i][3] == "NONE" for i in ids[:n]]
)
train = np.flatnonzero(keep)
if NUMBER == 5:
    focus = [i for i in train if fit[ids[i]][1] in ("Services", "Realty")]
    train = np.concatenate([train, focus, focus]).astype(int)
print("Test", NUMBER, base.MODEL, "training candidates", len(train))
logits = base.fit_fold(
    1, train, np.arange(n, len(ids)), tokens, labels, tokenizer, args
)
report(*base.best(rows, base.probability(logits), ids[n:] - len(fit), spans[n:]))
