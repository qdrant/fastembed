# Local FRIDA Embeddings V2 text-to-image retrieval

Download the [validated FP32 ONNX snapshot](https://huggingface.co/ai-babai/FRIDA-Embeddings-V2-2B-visual-onnx/tree/e3c662e783841e48f86544a33ae5d800e50ff5f8)
or build it with the [visual exporter](https://github.com/ai-babai/frida-visual-onnx).
Pass the snapshot directory to FastEmbed. The shared weights file is 8.87 GB.
The validated runtime version is ONNX Runtime 1.32.0.

```python
from fastembed import LateInteractionMultimodalEmbedding
from huggingface_hub import snapshot_download

snapshot = snapshot_download(
    "ai-babai/FRIDA-Embeddings-V2-2B-visual-onnx",
    revision="e3c662e783841e48f86544a33ae5d800e50ff5f8",
)
model = LateInteractionMultimodalEmbedding(
    "frida-embeddings-v2-2b",
    specific_model_path=snapshot,
    lazy_load=True,
)
query = next(iter(model.embed_text("Как включить двухфакторную аутентификацию?")))
pages = list(model.embed_image(["account-security.png", "password-reset.png"]))
scores = [(query @ page.T).max(axis=1).sum() for page in pages]
```

The local snapshot contains `text.onnx`, `image.onnx`, their external data at
the paths the graphs reference, and the original `tokenizer.json`,
`tokenizer_config.json`, `processor_config.json`, and `chat_template.jinja`.
The adapter implements the template's single-user text and image forms.
The local model name requires an explicit path. The catalog continues to
list downloadable models.

Both graphs take INT64 `input_ids` and `attention_mask` with shape `[1, S]`.
The image graph also takes FLOAT32 `pixel_values` with shape `[P, 1536]`
and INT64 `image_grid_thw` with shape `[1, 3]`. `S` and `P` are dynamic.
For a still image, the temporal grid dimension is 1. Both graphs export
FLOAT32 `sentence_embedding` `[1, 2048]` and `multivector_embeddings`
`[1, S, 128]`. The FastEmbed late-interaction API returns a matrix of
128-dimensional rows selected by the attention mask. The dense output can
be read from the ONNX graph.

FastEmbed groups items into work batches and invokes the graph once per
item. With `lazy_load=True`, each modality opens its own session on first
use. Parallel workers each load a session for their assigned modality.
The image processor honors EXIF orientation and converts the pixels to
RGB. The image preprocessor raises an error before decoding or resizing when
its resized grid would exceed **2,048 vision patches**. For example, an
image of 1,024 × 512 pixels fits exactly. Resize larger inputs explicitly.
FastEmbed uses Pillow for bicubic resizing. The original Transformers
Torchvision backend can round resized pixels differently.

## CUDA

The FP32 parity check on Linux and NVIDIA A40 used ONNX Runtime GPU 1.32.0
with the CUDA 13 libraries. To reproduce it, pass
`providers=[("CUDAExecutionProvider", {"use_tf32": "0"})]` to the constructor.
The default TF32 setting did not meet the token-level parity threshold.
The comparison ran the original PyTorch model with TF32 disabled as well.

## Generating canonical values

Use the original FRIDA checkpoint at revision
`bb08c032dd20ce5612ec644a989f90097574aac0` with Sentence Transformers
6.3.0 and Transformers 5.24.1 in a separate reference environment.
[Original FRIDA model card](https://huggingface.co/ai-forever/FRIDA-Embeddings-V2-2B).

```python
from PIL import Image
from sentence_transformers import SentenceTransformer

reference = SentenceTransformer(
    "ai-forever/FRIDA-Embeddings-V2-2B",
    revision="bb08c032dd20ce5612ec644a989f90097574aac0",
    model_kwargs={"dtype": "float32"},
)
query = "Как настроить двухфакторную аутентификацию для входа в аккаунт?"
with Image.open("account-security.png") as image:
    samples = (
        reference.encode_query([query], output_value=None)[0],
        reference.encode_document([image.convert("RGB")], output_value=None)[0],
    )
for sample in samples:
    mask = sample["attention_mask"].bool()
    dense = sample["sentence_embedding"].float().cpu().numpy()
    tokens = sample["multivector_embeddings"][mask].float().cpu().numpy()
    print(dense.shape, tokens.shape, dense[:7], tokens[:7, :7])
```

For a model PR, pin the export and processor revisions, record the
reference library versions, input bytes and precision, and generate the
expected values from the original implementation. Compare token IDs,
attention masks and image grids before comparing the two ONNX outputs.
Check the FastEmbed token rows and text-to-image MaxSim scores on portrait
and landscape inputs. Establish numerical tolerances on the actual export.
Synthetic graphs can validate adapter behavior and worker ordering.
