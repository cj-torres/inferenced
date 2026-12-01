# Masked token candidate scoring

The optional masked-language recipe installs through the model catalog. Its CPU ONNX worker evaluates one masked sentence and returns the probability of each replacement in the supplied order.

```sh
hf-infget install google-bert/bert-base-uncased
inference score bert-base-uncased-mask --text 'The sky is [MASK] today.' \
  --candidate blue --candidate red --candidate green --device cpu --json
```

Use `[MASK]` with BERT, DistilBERT, and mDeBERTa, and `<mask>` with RoBERTa and XLM-RoBERTa. Include one mask per query. Each candidate must replace it with a single ordinary token in the surrounding text. Each probability uses the full vocabulary as its denominator. The input limit is 128 tokens including special tokens. The worker reports an error if the sentence exceeds it.

Installation checks the checkpoint, tokenizer, and configuration fingerprints, exports the masked-position head to ONNX, then compares the candidate probabilities and five highest-ranked tokens with the native Transformers model on four sentences. Only the preparation environment uses PyTorch and Transformers. The serving environment uses ONNX Runtime and NumPy with Tokenizers or SentencePiece, depending on the checkpoint.

The mDeBERTa-v3-base recipe uses Microsoft’s six-layer generator checkpoint and the model’s SentencePiece vocabulary. It checks the enhanced mask decoder against the original Microsoft implementation before comparing the ONNX output. [Microsoft generator implementation](https://github.com/microsoft/DeBERTa/blob/4d7fe0bd4fb3c7d4f4005a7cafabde9800372098/DeBERTa/apps/models/masked_language_model.py)
