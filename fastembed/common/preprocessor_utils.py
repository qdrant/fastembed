import json
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from tokenizers import AddedToken, Tokenizer

from fastembed.common._tokenizers_compat import CompatTokenizer, wrap_tokenizer
from fastembed.image.transform.operators import Compose

ADDED_TOKEN_FIELDS = ("content", "single_word", "lstrip", "rstrip", "normalized")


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
    1e30 when the value is unknown, and some repos ship a 0 or a null. `enable_truncation`
    raises an `OverflowError` on the former and silently produces empty encodings on the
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


def load_tokenizer(
    model_dir: Path, *, pair_encoding: bool = False
) -> tuple[CompatTokenizer, dict[str, int]]:
    """Load a model's tokenizer, truncated to its context limit and padded to batch-longest.

    `pair_encoding` is for models that encode (query, document) pairs, e.g. cross-encoders:
    their serialized truncation strategy decides which of the two sequences is cut, so it is
    preserved, as is their serialized stride while it still fits the context limit.
    Single-sequence models always truncate with `longest_first` and no stride, as a serialized
    `only_second` strategy raises on a single sequence instead of truncating it.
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

    tokenizer = wrap_tokenizer(Tokenizer.from_file(str(tokenizer_path)))
    # enable_truncation resets the direction, strategy and stride unless they are passed. The
    # direction is resolved as in transformers: tokenizer_config.json, then tokenizer.json,
    # then right. The strategy and stride come from tokenizer.json, see `pair_encoding` above.
    truncation = tokenizer.truncation or {}
    # The stride is the overlap between overflowing chunks, serialized against the serialized
    # max_length. `max_context` can be smaller than that, and tokenizers requires
    # stride < max_length, so a stride that no longer fits is dropped to 0 rather than clamped
    # to an overlap the model never declared. Single-sequence models never consumed the
    # overlap, so they keep the previous reset-to-0 behaviour.
    serialized_stride = truncation.get("stride", 0)
    stride = serialized_stride if pair_encoding and 0 <= serialized_stride < max_context else 0
    tokenizer.enable_truncation(
        max_length=max_context,
        stride=stride,
        strategy=truncation.get("strategy", "longest_first") if pair_encoding else "longest_first",
        direction=tokenizer_config.get("truncation_side") or truncation.get("direction", "right"),
    )

    # Registered before the padding is resolved: the map may name a pad token that
    # tokenizer.json does not carry, and it only gets an id once it is added.
    for token in iter_special_tokens(tokens_map):
        if isinstance(token, str):
            tokenizer.add_special_tokens([token])
        elif isinstance(token, dict):
            # tokenizers 1.x rejects unknown keys and sets the default of `normalized` from
            # `special` right here, not when the token is added
            fields = {key: token[key] for key in ADDED_TOKEN_FIELDS if key in token}
            tokenizer.add_special_tokens([AddedToken(**fields, special=True)])

    # Padding is always normalized to batch-longest. A serialized fixed length shorter than the
    # truncation limit leaves longer encodings untouched, which produces ragged batches, and a
    # fixed length equal to it pads every batch to the maximum. Pad token metadata is taken from
    # the serialized settings. The direction follows transformers: `padding_side` from
    # tokenizer_config.json wins over the serialized direction, since some models pad on the left
    # and set it only in the config.
    padding = tokenizer.padding or {}
    pad_token = padding.get("pad_token") or tokenizer_config.get("pad_token")
    if isinstance(pad_token, dict):
        pad_token = pad_token.get("content")
    if pad_token is None:
        raise ValueError(f"Could not find a pad token for {model_dir}")

    # The vocabulary is the last resort, not a hardcoded 0: that silently disagrees with
    # `pad_token` for every model whose pad token is not the first entry.
    pad_id = padding.get("pad_id", config.get("pad_token_id"))
    if pad_id is None:
        pad_id = tokenizer.token_to_id(pad_token)
    if pad_id is None:
        raise ValueError(f"Could not resolve an id for the pad token {pad_token!r} in {model_dir}")

    tokenizer.enable_padding(
        direction=tokenizer_config.get("padding_side") or padding.get("direction", "right"),
        pad_id=pad_id,
        pad_type_id=padding.get("pad_type_id", 0),
        pad_token=pad_token,
        pad_to_multiple_of=padding.get("pad_to_multiple_of"),
        length=None,
    )

    special_token_to_id = {
        token.content: token_id
        for token_id, token in tokenizer.get_added_tokens_decoder().items()
        if token.special
    }

    return tokenizer, special_token_to_id


def load_preprocessor(model_dir: Path) -> Compose:
    preprocessor_config_path = model_dir / "preprocessor_config.json"
    if not preprocessor_config_path.exists():
        raise ValueError(f"Could not find preprocessor_config.json in {model_dir}")

    with open(str(preprocessor_config_path), encoding="utf-8") as preprocessor_config_file:
        preprocessor_config = json.load(preprocessor_config_file)
        transforms = Compose.from_config(preprocessor_config)
    return transforms
