# Text-to-image retrieval with FRIDA Embeddings V2

FRIDA Embeddings V2 is a multilingual late-interaction model for retrieving
images, including scanned documents, from text queries. FastEmbed downloads
the published FP32 snapshot at its pinned revision. The graphs share 8.87 GB
of weights. The validated runtime is ONNX Runtime 1.32.0.
[ONNX snapshot](https://huggingface.co/ai-babai/FRIDA-Embeddings-V2-2B-visual-onnx/tree/e3c662e783841e48f86544a33ae5d800e50ff5f8).

```python
from PIL import Image, ImageOps

from fastembed import LateInteractionMultimodalEmbedding


def prepare_page(path):
    with Image.open(path) as source:
        page = ImageOps.exif_transpose(source).convert("RGB")
    page.thumbnail((704, 704), Image.Resampling.LANCZOS)
    return page


model = LateInteractionMultimodalEmbedding(
    model_name="frida-embeddings-v2-2b",
    lazy_load=True,
)
query = next(iter(model.embed_text("Как включить двухфакторную аутентификацию?")))
files = ["account-security.png", "password-reset.png"]
embeddings = model.embed_image(prepare_page(path) for path in files)
scores = [(query @ page.T).max(axis=1).sum() for page in embeddings]
```

The thumbnail step preserves the aspect ratio and fits ordinary scans or
photos within the FastEmbed adapter's limit of 2,048 vision patches per
image. This limit bounds memory use. FastEmbed applies the model's resize
and patching rules afterward. Pillow and Torchvision can round resized pixels differently.

Use `cache_dir` to select the cache and `local_files_only=True` or
`HF_HUB_OFFLINE=1` to use a cached copy. Pass `specific_model_path` to use an
explicit local snapshot. Keep the two graphs, shared `weights.data`, and
processor and tokenizer files together in that directory.

With `lazy_load=True`, FastEmbed opens each modality's ONNX session on first
use. Each inference call processes one input and returns a matrix of
128-dimensional token vectors. Parallel workers each load a session for
their assigned modality. Account for the session memory when setting
`parallel`.

## CUDA

The FP32 parity check on Linux and NVIDIA A40 used ONNX Runtime GPU 1.32.0
with the CUDA 13 libraries. To reproduce it, pass
`providers=[("CUDAExecutionProvider", {"use_tf32": "0"})]` to the constructor.
The default TF32 setting did not meet the token-level parity threshold.
The comparison ran the original PyTorch model with TF32 disabled as well.

With `device_ids=[0, 1]` and `parallel=2`, each worker uses its assigned GPU
and keeps the other CUDA provider options, including `use_tf32`. If you set
a device ID only in the provider options, all workers use that device.

## Reproducing the canonical test values

Use the original FRIDA checkpoint with Sentence Transformers 6.3.0 and
Transformers 5.24.1 in a separate reference environment.
[Original FRIDA model card](https://huggingface.co/ai-forever/FRIDA-Embeddings-V2-2B).

Run from the FastEmbed checkout with the canonical page fixture. Set
`FASTEMBED_CACHE_PATH` to a disk-backed directory with room for the weights
when running the canonical tests manually.

```python
from PIL import Image
from sentence_transformers import SentenceTransformer
import torch

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
reference = SentenceTransformer(
    "ai-forever/FRIDA-Embeddings-V2-2B",
    revision="bb08c032dd20ce5612ec644a989f90097574aac0",
    model_kwargs={"dtype": "float32", "attn_implementation": "eager"},
)
query = "Как настроить двухфакторную аутентификацию для входа в аккаунт?"
with Image.open("tests/misc/frida-page.png") as image:
    samples = (
        reference.encode_query([query], output_value=None)[0],
        reference.encode_document([image.convert("RGB")], output_value=None)[0],
    )
for sample in samples:
    mask = sample["attention_mask"].bool()
    tokens = sample["multivector_embeddings"][mask].float().cpu().numpy()
    print(tokens.shape, tokens[4:7, :7].round(6))
```
