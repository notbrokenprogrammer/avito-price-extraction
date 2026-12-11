import json

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

from prices import MASK, candidates

ENCODER = "intfloat/multilingual-e5-small"
REVISION = "614241f622f53c4eeff9890bdc4f31cfecc418b3"


def words(text):
    return MASK.sub(" ", text.lower()).split()


def contexts(rows):
    for row in rows:
        messages = json.loads(row["payload"])
        for i, message in enumerate(messages):
            if message["side"]:
                continue
            text = message["text"]
            prev = words(messages[i - 1]["text"])[-10:] if i else []
            nxt = words(messages[i + 1]["text"])[:10] if i + 1 < len(messages) else []
            for a, b in candidates(text):
                left = " ".join(words(text[:a])[-12:])
                right = " ".join(words(text[b:])[:14])
                yield f"passage: Клиент: {left} «{text[a:b]}» {right}. До: {' '.join(prev)}. Ответ: {' '.join(nxt)}"


@torch.inference_mode()
def encode(rows, encoder):
    tokenizer = AutoTokenizer.from_pretrained(encoder, revision=REVISION)
    model = AutoModel.from_pretrained(encoder, revision=REVISION).eval()
    torch.set_num_threads(min(4, torch.get_num_threads()))
    texts = list(contexts(rows))
    vectors = np.empty((len(texts), model.config.hidden_size), dtype=np.float32)
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    for start in range(0, len(order), 32):
        ids = order[start:start + 32]
        batch = tokenizer([texts[i] for i in ids], padding=True, truncation=True,
                          max_length=100, return_tensors="pt")
        states = model(**batch).last_hidden_state
        mask = batch["attention_mask"].unsqueeze(-1)
        mean = (states * mask).sum(1) / mask.sum(1)
        vectors[ids] = torch.nn.functional.normalize(mean).numpy()
    return vectors
