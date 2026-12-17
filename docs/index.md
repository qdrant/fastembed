# ⚡️ What is FastEmbed?

FastEmbed is a lightweight, fast, Python library built for embedding generation. We [support popular text models](https://qdrant.github.io/fastembed/examples/Supported_Models/). Please [open a Github issue](https://github.com/qdrant/fastembed/issues/new) if you want us to add a new model.

1. Light & Fast
    - Quantized model weights
    - ONNX Runtime for inference

2. Accuracy/Recall
    - Better than OpenAI Ada-002
    - Default is Flag Embedding, which has shown good results on the [MTEB](https://huggingface.co/spaces/mteb/leaderboard) leaderboard
    - List of [supported models](https://qdrant.github.io/fastembed/examples/Supported_Models/) - including multilingual models

Here is an example for [Retrieval Embedding Generation](https://qdrant.github.io/fastembed/qdrant/Retrieval_with_FastEmbed/) and how to use [FastEmbed with Qdrant](https://qdrant.github.io/fastembed/qdrant/Usage_With_Qdrant/).

## 🚀 Installation

To install the FastEmbed library, pip works:

```bash
pip install fastembed
```

## 📖 Usage

```python
from fastembed import TextEmbedding

documents: list[str] = [
    "passage: Hello, World!",
    "query: Hello, World!",
    "passage: This is an example passage.",
    "fastembed is supported by and maintained by Qdrant."
]
embedding_model = TextEmbedding()
embeddings: list[np.ndarray] = embedding_model.embed(documents)
```

## Model cache

FastEmbed downloads model files the first time a model is initialized. By default, the cache directory is named `fastembed_cache` inside the system temporary directory. If that directory is cleaned up between runs, models may need to be downloaded again.

To use a persistent cache directory, pass `cache_dir` when creating a model:

```python
import os

from fastembed import TextEmbedding

embedding_model = TextEmbedding(cache_dir=os.path.expanduser("~/.cache/fastembed"))
```

You can also set the `FASTEMBED_CACHE_PATH` environment variable to choose the default cache directory for model classes that do not receive an explicit `cache_dir`:

```bash
export FASTEMBED_CACHE_PATH=$HOME/.cache/fastembed
```

When running FastEmbed in a container, mount the cache directory as a volume so downloaded model files are kept when the container is recreated. The container user must be able to write to the volume.

## Usage with Qdrant

Installation with Qdrant Client in Python:

```bash
pip install qdrant-client[fastembed]
```

Might have to use ```pip install 'qdrant-client[fastembed]'``` on zsh.

```python
from qdrant_client import QdrantClient, models

# Initialize the client
client = QdrantClient(":memory:")  # Using an in-process Qdrant

model_name = "sentence-transformers/all-MiniLM-L6-v2"
payload = [
    {"document": "Qdrant has Langchain integrations", "source": "Langchain-docs"},
    {"document": "Qdrant also has Llama Index integrations", "source": "Llama-index-docs"},
]
docs = [models.Document(text=data["document"], model=model_name) for data in payload]
ids = [42, 2]

client.create_collection(
    "demo_collection",
    vectors_config=models.VectorParams(
        size=client.get_embedding_size(model_name), distance=models.Distance.COSINE
    ),
)

client.upload_collection(
    collection_name="demo_collection",
    vectors=docs,
    ids=ids,
    payload=payload,
)

search_result = client.query_points(
    collection_name="demo_collection",
    query=models.Document(text="This is a query document", model=model_name),
).points
print(search_result)
```
