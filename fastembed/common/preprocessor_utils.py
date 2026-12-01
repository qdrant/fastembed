import json
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any, Literal

from tokenizers import AddedToken, CompiledTokenizer, Padding, Tokenizer, Truncation

from fastembed.image.transform.operators import Compose


def load_special_tokens(model_dir: Path) -> dict[str, Any]:
    """Read special_tokens_map.json, treating an absent file as an empty map."""
    tokens_map_path = model_dir / "special_tokens_map.json"
    if not tokens_map_path.exists():
        return {}

    with open(str(tokens_map_path), encoding="utf-8") as tokens_map_file:
        tokens_map = json.load(tokens_map_file)

    return tokens_map


def iter_special_tokens(tokens_map: dict[str, Any]) -> Iterator[str | dict[str, Any]]:
    """Yield the individual tokens declared in a special tokens map.

    Most keys hold one token, but `additional_special_tokens` holds a list of them.
    """
    for value in tokens_map.values():
        if isinstance(value, list):
            yield from value
        else:
            yield value


def _valid_context(value: Any) -> int | None:
    """Return `value` if it can be used as a truncation limit, `None` otherwise.

    Config files do not always carry a real limit: transformers writes `model_max_length` as
    1e30 when the value is unknown, and some repos ship a 0 or a null. `Truncation` raises an
    `OverflowError` on the former and silently produces empty encodings on the
    latter, so both are rejected here rather than passed through.
    """
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    if not 0 < value <= sys.maxsize:
        return None
    return value


def _resolve_max_context(tokenizer_config: dict[str, Any], model_dir: Path) -> int:
    """Pick the truncation limit, preferring the stricter of the two tokenizer config keys.

    `config.json:max_position_embeddings` deliberately is not used as a fallback: it is the size
    of the position table, not the usable context, and the two differ per architecture, e.g.
    roberta reports 514 for a usable 512.
    """
    candidates = [
        context
        for context in (
            _valid_context(tokenizer_config.get("model_max_length")),
            _valid_context(tokenizer_config.get("max_length")),
        )
        if context is not None
    ]
    if not candidates:
        raise ValueError(
            f"Could not determine the maximum context length for {model_dir}. Set a positive "
            "`model_max_length` or `max_length` in tokenizer_config.json."
        )

    return min(candidates)


def _side(value: Any, default: Literal["left", "right"]) -> Literal["left", "right"]:
    """A truncation or padding direction from a config file, or `default` when it has none."""
    if value == "left":
        return "left"
    if value == "right":
        return "right"
    return default


def load_tokenizer(model_dir: Path) -> Tokenizer:
    """Load a model's tokenizer with fastembed's truncation and padding.

    Returns the editable tokenizer. Callers adjust it further if they need to, then `compile()`
    it once into the tokenizer that encodes, and read the special token ids from that with
    `special_token_ids`. Compiling is the costly part of loading, about 35 ms for a 30k
    vocabulary and 430 ms for a 250k one, so it happens here only when the pad id has to be
    looked up in the vocabulary.
    """
    tokenizer_path = model_dir / "tokenizer.json"
    if not tokenizer_path.exists():
        raise ValueError(f"Could not find tokenizer.json in {model_dir}")

    tokenizer_config_path = model_dir / "tokenizer_config.json"
    if not tokenizer_config_path.exists():
        raise ValueError(f"Could not find tokenizer_config.json in {model_dir}")

    # config.json is optional: transformers v5 no longer writes it for every model.
    config_path = model_dir / "config.json"
    config: dict[str, Any] = {}
    if config_path.exists():
        with open(str(config_path), encoding="utf-8") as config_file:
            config = json.load(config_file)

    with open(str(tokenizer_config_path), encoding="utf-8") as tokenizer_config_file:
        tokenizer_config = json.load(tokenizer_config_file)

    max_context = _resolve_max_context(tokenizer_config, model_dir)

    tokens_map = load_special_tokens(model_dir)

    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    # The truncation strategy is reset to longest_first. The direction is resolved as in
    # transformers: tokenizer_config.json, then tokenizer.json, then right.
    serialized_truncation = tokenizer.truncation
    tokenizer.truncation = Truncation(
        max_context,
        strategy="longest_first",
        direction=_side(
            tokenizer_config.get("truncation_side"),
            serialized_truncation.direction if serialized_truncation else "right",
        ),
    )

    # Registered before the padding is resolved: the map may name a pad token that
    # tokenizer.json does not carry, and it only gets an id once it is added.
    for token in iter_special_tokens(tokens_map):
        if isinstance(token, str):
            tokenizer.add_special_tokens([token])
        elif isinstance(token, dict):
            tokenizer.add_special_tokens([AddedToken(**token)])

    # Padding is always normalized to batch-longest. A serialized fixed length shorter than the
    # truncation limit leaves longer encodings untouched, which produces ragged batches, and a
    # fixed length equal to it pads every batch to the maximum. Pad token metadata is taken from
    # the serialized settings. The direction follows transformers: `padding_side` from
    # tokenizer_config.json wins over the serialized direction, since some models pad on the left
    # and set it only in the config.
    padding = tokenizer.padding
    pad_token = (padding.pad_token if padding else None) or tokenizer_config.get("pad_token")
    if isinstance(pad_token, dict):
        pad_token = pad_token.get("content")
    if pad_token is None:
        raise ValueError(f"Could not find a pad token for {model_dir}")

    # The vocabulary is the last resort, not a hardcoded 0: that silently disagrees with
    # `pad_token` for every model whose pad token is not the first entry.
    pad_id = padding.pad_id if padding else config.get("pad_token_id")
    if pad_id is None:
        # Only a compiled tokenizer looks up ids, and added tokens get theirs when it compiles.
        # The padding set next needs another compile, by the caller, so a model that gets here
        # compiles twice.
        pad_id = tokenizer.compile().token_to_id(pad_token)
    if pad_id is None:
        raise ValueError(f"Could not resolve an id for the pad token {pad_token!r} in {model_dir}")

    tokenizer.padding = Padding(
        direction=_side(
            tokenizer_config.get("padding_side"), padding.direction if padding else "right"
        ),
        pad_id=pad_id,
        pad_type_id=padding.pad_type_id if padding else 0,
        pad_token=pad_token,
        length=None,
        pad_to_multiple_of=padding.pad_to_multiple_of if padding else None,
    )

    return tokenizer


def special_token_ids(tokenizer: CompiledTokenizer) -> dict[str, int]:
    """The id of every special token, including those `load_tokenizer` added from the map.

    Read from the compiled tokenizer, because added tokens get their ids when it compiles.
    """
    return {
        token.content: token_id
        for token_id, token in tokenizer.added_tokens.items()
        if token.special
    }


def load_preprocessor(model_dir: Path) -> Compose:
    preprocessor_config_path = model_dir / "preprocessor_config.json"
    if not preprocessor_config_path.exists():
        raise ValueError(f"Could not find preprocessor_config.json in {model_dir}")

    with open(str(preprocessor_config_path), encoding="utf-8") as preprocessor_config_file:
        preprocessor_config = json.load(preprocessor_config_file)
        transforms = Compose.from_config(preprocessor_config)
    return transforms
