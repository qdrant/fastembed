"""Support tokenizers 0.x and 1.x.

tokenizers 1.0 split `Tokenizer` into an editable tokenizer, which holds the settings, and a
`CompiledTokenizer` built from it, which encodes. `wrap_tokenizer` gives fastembed the 0.x
interface it is written against on both versions.
"""

from typing import Any, cast

import tokenizers
from tokenizers import Encoding, Tokenizer

TOKENIZERS_V1 = int(tokenizers.__version__.split(".")[0]) >= 1

if TOKENIZERS_V1:
    from tokenizers import Padding, Truncation  # type: ignore[attr-defined]


class _V1Tokenizer:
    """The 0.x `Tokenizer` methods fastembed calls, on top of a tokenizers 1.x `Tokenizer`.

    Settings go to the editable tokenizer, which is compiled again on the next encode.
    """

    def __init__(self, tokenizer: Any) -> None:
        self._tokenizer = tokenizer
        self._compiled: Any = None

    def _encoder(self) -> Any:
        if self._compiled is None:
            self._compiled = self._tokenizer.compile()
        return self._compiled

    @property
    def model(self) -> Any:
        return self._tokenizer.model

    @property
    def padding(self) -> dict[str, Any] | None:
        padding = self._tokenizer.padding
        if padding is None:
            return None
        return {
            "length": padding.length,
            "pad_to_multiple_of": padding.pad_to_multiple_of,
            "pad_id": padding.pad_id,
            "pad_token": padding.pad_token,
            "pad_type_id": padding.pad_type_id,
            "direction": padding.direction,
        }

    @property
    def truncation(self) -> dict[str, Any] | None:
        truncation = self._tokenizer.truncation
        if truncation is None:
            return None
        return {
            "max_length": truncation.max_length,
            "stride": 0,
            "strategy": truncation.strategy,
            "direction": truncation.direction,
        }

    def enable_padding(self, **kwargs: Any) -> None:
        self._tokenizer.padding = Padding(**kwargs)
        self._compiled = None

    def no_padding(self) -> None:
        self._tokenizer.padding = None
        self._compiled = None

    def enable_truncation(self, max_length: int, **kwargs: Any) -> None:
        self._tokenizer.truncation = Truncation(max_length, **kwargs)
        self._compiled = None

    def no_truncation(self) -> None:
        self._tokenizer.truncation = None
        self._compiled = None

    def add_special_tokens(self, tokens: list[Any]) -> int:
        self._compiled = None
        return self._tokenizer.add_special_tokens(tokens)

    def save(self, path: str, pretty: bool = True) -> None:
        self._tokenizer.save(path, pretty)

    def encode_batch_fast(self, inputs: list[Any], add_special_tokens: bool = True) -> Any:
        # 1.x never computes the offsets, which is all that encode_batch_fast skipped
        return self._encoder().encode_batch(inputs, add_special_tokens=add_special_tokens)

    def get_added_tokens_decoder(self) -> Any:
        return self._encoder().added_tokens

    def __getattr__(self, name: str) -> Any:
        # encode, encode_batch, decode, decode_tokens, token_to_id, id_to_token, get_vocab
        return getattr(self._encoder(), name)


def wrap_tokenizer(tokenizer: Tokenizer) -> Tokenizer:
    """Give a loaded tokenizer the 0.x interface, which a 0.x tokenizer already has."""
    return cast(Tokenizer, _V1Tokenizer(tokenizer)) if TOKENIZERS_V1 else tokenizer


def encoding_tokens(tokenizer: Any, encoding: Encoding) -> list[str]:
    """The token strings of an encoding, which 1.x encodings no longer carry."""
    if TOKENIZERS_V1:
        return tokenizer.decode_tokens(encoding, skip_special_tokens=False)
    return encoding.tokens
