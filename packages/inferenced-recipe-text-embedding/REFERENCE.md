# Xenova MiniLM reference

The Xenova MiniLM repository publishes converted ONNX networks and a tokenizer. Its model config identifies `sentence-transformers/all-MiniLM-L6-v2` as the original checkpoint. Inferenced verifies Xenova's full-precision graph, tokenizer and processor files by digest. During installation it compares the serving pipeline with token IDs, attention masks, truncation decisions and native FP32 vectors for the original qualification texts. [Xenova conversion](https://huggingface.co/Xenova/all-MiniLM-L6-v2/tree/751bff37182d3f1213fa05d7196b954e230abad9) · [Original checkpoint](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/tree/1110a243fdf4706b3f48f1d95db1a4f5529b4d41)

The optional wheel contains the compressed reference outputs in `inferenced_recipe_text_embedding/minilm-reference.json.gz`. They were calculated with Transformers 5.5.0 and CPU PyTorch 2.11.0 from the original safetensors. The fixture records the original repository, revision and weight digest. Preparation of the Xenova model uses the original 256-token limit, attention-masked mean pooling and L2 normalization.

To regenerate the fixture in the reference environment, supply the acquired original MiniLM source directory containing its verified receipt.

```shell
python -m inferenced_recipe_text_embedding.reference \
  --source /path/to/acquired/sentence-transformers--all-MiniLM-L6-v2 \
  --output minilm-reference.json.gz
```
