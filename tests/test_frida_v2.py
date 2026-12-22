import json
from pathlib import Path

import pytest

from fastembed import LateInteractionMultimodalEmbedding


@pytest.mark.parametrize(
    ("texts", "expected"),
    [
        ("word", 1),
        (["word", "", "word word word word word", "word word"], 1 + 0 + 4 + 2),
    ],
)
def test_frida_token_count_excludes_post_processor_tokens(
    tmp_path: Path, texts: str | list[str], expected: int
) -> None:
    # Both tokenizers 0.x and 1.x can load this snapshot. The post-processor would
    # add two tokens per input if raw token counting enabled special tokens.
    tokenizer = {
        "model": {
            "type": "WordLevel",
            "vocab": {"[UNK]": 0, "[PAD]": 1, "[CLS]": 2, "[SEP]": 3, "word": 4},
            "unk_token": "[UNK]",
        },
        "pre_tokenizer": {"type": "WhitespaceSplit"},
        "post_processor": {"type": "BertProcessing", "sep": ["[SEP]", 3], "cls": ["[CLS]", 2]},
    }
    (tmp_path / "tokenizer.json").write_text(json.dumps(tokenizer))
    (tmp_path / "tokenizer_config.json").write_text(
        json.dumps({"model_max_length": 4, "pad_token": "[PAD]"})
    )
    (tmp_path / "text.onnx").touch()
    (tmp_path / "image.onnx").touch()
    model = LateInteractionMultimodalEmbedding(
        "frida-embeddings-v2-2b",
        cache_dir=str(tmp_path),
        specific_model_path=str(tmp_path),
        lazy_load=True,
    )

    assert model.token_count(texts, batch_size=2) == expected
