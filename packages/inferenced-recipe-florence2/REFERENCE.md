# Florence-2 caption qualification

The recipe loads the original FP16 weights of `microsoft/Florence-2-base` as FP32 on CPU. It checks all six hundred and sixty-six source tensors, including the zero output bias. The native implementation uses the model's original 51,289-token vocabulary and tied decoder embeddings. The reference worker uses the built-in Transformers Florence implementation with the checkpoint's native image processor and greedy generation.

The two qualification images are generated in `cases.py`. Their token IDs, texts and selected raw logits in `baseline.json` came from the independent official Transformers conversion. Both implementations produced identical values on the qualification host. The ONNX worker must reproduce both caption sequences and stay within 0.02 of each native selected logit. [Original checkpoint](https://huggingface.co/microsoft/Florence-2-base/tree/5ca5edf5bd017b9919c05d08aebef5e4c7ac3bac) · [Official Transformers conversion](https://huggingface.co/florence-community/Florence-2-base/tree/00921df66db728a9ceb750f5eca43e5c203a2051)

Request a short caption for one image with `inference generate florence2-base-caption --image photo.png --device cpu`. The recipe applies the `<CAPTION>` prompt and returns up to 48 tokens.
