"""Support tokenizers 0.x and 1.x.

tokenizers 1.0 split `Tokenizer` into an editable tokenizer, which holds the settings, and a
`CompiledTokenizer` built from it, which encodes. fastembed keeps the editable `Tokenizer` and
goes through these functions, which work on both versions.
"""

import weakref
from typing import Any

import tokenizers
from tokenizers import AddedToken, Encoding, Tokenizer

TOKENIZERS_V1 = int(tokenizers.__version__.split(".")[0]) >= 1

if TOKENIZERS_V1:
    from tokenizers import Padding, Truncation  # type: ignore[attr-defined]

# the compiled tokenizers of 1.x, dropped when their tokenizer changes or goes away
_compiled: "weakref.WeakKeyDictionary[Tokenizer, Any]" = weakref.WeakKeyDictionary()


def _encoder(tokenizer: Tokenizer) -> Any:
    if not TOKENIZERS_V1:
        return tokenizer
    compiled = _compiled.get(tokenizer)
    if compiled is None:
        compiled = _compiled[tokenizer] = tokenizer.compile()  # type: ignore[attr-defined]
    return compiled


def get_padding(tokenizer: Tokenizer) -> dict[str, Any] | None:
    padding: Any = tokenizer.padding
    if not TOKENIZERS_V1 or padding is None:
        return padding
    return {
        "length": padding.length,
        "pad_to_multiple_of": padding.pad_to_multiple_of,
        "pad_id": padding.pad_id,
        "pad_token": padding.pad_token,
        "pad_type_id": padding.pad_type_id,
        "direction": padding.direction,
    }


def get_truncation(tokenizer: Tokenizer) -> dict[str, Any] | None:
    truncation: Any = tokenizer.truncation
    if not TOKENIZERS_V1 or truncation is None:
        return truncation
    return {
        "max_length": truncation.max_length,
        "stride": 0,
        "strategy": truncation.strategy,
        "direction": truncation.direction,
    }


def set_padding(tokenizer: Tokenizer, **kwargs: Any) -> None:
    """Pad with the keyword arguments of 0.x `Tokenizer.enable_padding`."""
    if TOKENIZERS_V1:
        tokenizer.padding = Padding(**kwargs)  # type: ignore[misc]
        _compiled.pop(tokenizer, None)
    else:
        tokenizer.enable_padding(**kwargs)


def disable_padding(tokenizer: Tokenizer) -> None:
    if TOKENIZERS_V1:
        tokenizer.padding = None  # type: ignore[misc]
        _compiled.pop(tokenizer, None)
    else:
        tokenizer.no_padding()


def set_truncation(tokenizer: Tokenizer, max_length: int, **kwargs: Any) -> None:
    """Truncate with the keyword arguments of 0.x `Tokenizer.enable_truncation`."""
    if TOKENIZERS_V1:
        tokenizer.truncation = Truncation(max_length, **kwargs)  # type: ignore[misc]
        _compiled.pop(tokenizer, None)
    else:
        tokenizer.enable_truncation(max_length, **kwargs)


def disable_truncation(tokenizer: Tokenizer) -> None:
    if TOKENIZERS_V1:
        tokenizer.truncation = None  # type: ignore[misc]
        _compiled.pop(tokenizer, None)
    else:
        tokenizer.no_truncation()


def add_special_tokens(tokenizer: Tokenizer, tokens: list[str | AddedToken]) -> int:
    if TOKENIZERS_V1:
        _compiled.pop(tokenizer, None)
    return tokenizer.add_special_tokens(tokens)


def added_tokens(tokenizer: Tokenizer) -> dict[int, AddedToken]:
    if TOKENIZERS_V1:
        return _encoder(tokenizer).added_tokens
    return tokenizer.get_added_tokens_decoder()


def encode(tokenizer: Tokenizer, text: str, add_special_tokens: bool = True) -> Encoding:
    return _encoder(tokenizer).encode(text, add_special_tokens=add_special_tokens)


def encode_batch(tokenizer: Tokenizer, inputs: list[Any]) -> list[Encoding]:
    return _encoder(tokenizer).encode_batch(inputs)


def encode_batch_fast(
    tokenizer: Tokenizer, inputs: list[Any], add_special_tokens: bool = True
) -> list[Encoding]:
    """Encode without the character offsets, which 1.x never computes."""
    if TOKENIZERS_V1:
        return _encoder(tokenizer).encode_batch(inputs, add_special_tokens=add_special_tokens)
    return tokenizer.encode_batch_fast(inputs, add_special_tokens=add_special_tokens)


def decode(tokenizer: Tokenizer, ids: list[int]) -> str:
    return _encoder(tokenizer).decode(ids)


def get_vocab(tokenizer: Tokenizer) -> dict[str, int]:
    return _encoder(tokenizer).get_vocab()


def token_to_id(tokenizer: Tokenizer, token: str) -> int | None:
    return _encoder(tokenizer).token_to_id(token)


def id_to_token(tokenizer: Tokenizer, token_id: int) -> str | None:
    return _encoder(tokenizer).id_to_token(token_id)


def encoding_tokens(tokenizer: Tokenizer, encoding: Encoding) -> list[str]:
    """The token strings of an encoding, which 1.x encodings no longer carry."""
    if TOKENIZERS_V1:
        return _encoder(tokenizer).decode_tokens(encoding, skip_special_tokens=False)
    return encoding.tokens
