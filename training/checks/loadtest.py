"""Check that the published Hindi weights fit the trainer, and that its tokenizer can write mixed sentences."""

from hindi_model import build, tokenizer

SENTENCES = (
    "कल की meeting का presentation email कर दो.",
    "Let us move to the next agenda item.",
    "API deploy हो गया, 20% budget बचा है.",
)
for text in SENTENCES:
    pieces = tokenizer.encode(text, "hi")
    print("tokenizer", "ok" if tokenizer.decode(pieces).strip() == text and 2 not in pieces else "DIFFERS", text)

model, weights = build()
own = model.state_dict()
unfit = [name for name, tensor in weights.items() if name not in own or own[name].shape != tensor.shape]
new = [name for name in own if name not in weights]
print(f"{len(weights) - len(unfit)} of {len(weights)} tensors fit. Not in the published weights: {new}")
assert not unfit, unfit
