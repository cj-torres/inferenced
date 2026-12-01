# Third-party components

The distributions built from this repository contain the daemon, clients, schemas and small test fixtures. Model weights and exported graphs are obtained or built separately. Consult the model card, license and any additional terms for the exact revision of each model or adapter you use.

The Python package manifests list the dependencies for the supervisor, CPU runtime, vision processors and downloader. Each installed package supplies its own license information. Linux, systemd and Bubblewrap come from the host. The C client uses the platform's C library, pthreads and libm.

The optional image examples use the model authors' published architectures and checkpoints. The image compatibility guide links to the sources of Nyx, its SigLIP text encoder, FLUX.2 Klein base 4B and the pixel-art LoRA. The examples generate derived graphs locally. [Image model sources](docs/image-models.md)

The speech clips in the reference suite were synthesized with Flite and eSpeak NG. The fixture documentation identifies the voices, inputs and commands for reproducing their audio. [Audio fixtures](packages/inferenced-recipe-whisper/inferenced_recipe_whisper/fixtures/README.md)

The optional Japanese and Portuguese wav2vec2 worker ships two FLEURS speech recordings under CC BY 4.0. Its fixture notice identifies the original data, speakers' utterances, audio conversion and attribution. The text worker also includes compressed native MiniLM outputs as a reference for the Xenova graph. [FLEURS fixture notice](packages/inferenced-recipe-ctc-asr/inferenced_recipe_ctc_asr/fixtures/README.md) · [MiniLM reference provenance](packages/inferenced-recipe-text-embedding/REFERENCE.md)

Standalone builds fetch the reviewed upstream assets at the revisions recorded in the ranked manifest. XTTS-v2 uses the Coqui Public Model License. Its generated package includes a copy of the source license. [XTTS-v2 license and usage](docs/xtts-onnx.md)
