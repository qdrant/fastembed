"""Support tokenizers 0.x and 1.x.

tokenizers 1.0 split `Tokenizer` into an editable tokenizer, which holds the settings, and a
`CompiledTokenizer` built from it, which encodes. `wrap_tokenizer` gives fastembed the 0.x
interface it is written against on both versions.
"""

from collections.abc import Sequence
from copy import copy
from typing import Any, Protocol

import tokenizers
from tokenizers import AddedToken, Encoding, Tokenizer

TOKENIZERS_V1 = int(tokenizers.__version__.split(".")[0]) >= 1

if TOKENIZERS_V1:
    from tokenizers import Padding, Truncation  # type: ignore[attr-defined]


class CompatTokenizer(Protocol):
    """The part of a 0.x `Tokenizer` that fastembed uses."""

    @property
    def model(self) -> Any: ...
    @property
    def normalizer(self) -> Any: ...
    @normalizer.setter
    def normalizer(self, value: Any) -> None: ...
    @property
    def padding(self) -> dict[str, Any] | None: ...
    @property
    def truncation(self) -> dict[str, Any] | None: ...
    def enable_padding(self, **kwargs: Any) -> None: ...
    def no_padding(self) -> None: ...
    def enable_truncation(self, max_length: int, **kwargs: Any) -> None: ...
    def no_truncation(self) -> None: ...
    def add_special_tokens(self, tokens: list[Any], /) -> int: ...
    def save(self, path: str, /) -> None: ...
    def encode(self, sequence: Any, /, *, add_special_tokens: bool = True) -> Encoding: ...
    def encode_batch(self, inputs: Sequence[Any], /) -> list[Encoding]: ...
    def encode_batch_fast(
        self, inputs: Sequence[Any], /, *, add_special_tokens: bool = True
    ) -> list[Encoding]: ...
    def decode(self, ids: Sequence[int], /) -> str: ...
    def token_to_id(self, token: str, /) -> int | None: ...
    def id_to_token(self, token_id: int, /) -> str | None: ...
    def get_vocab(self) -> dict[str, int]: ...
    def get_added_tokens_decoder(self) -> dict[int, AddedToken]: ...


class _V1Tokenizer:
    """`CompatTokenizer` on top of a tokenizers 1.x `Tokenizer`.

    Settings go to the editable tokenizer. Padding and truncation are passed with every encode,
    so only new special tokens or a new normalizer need the tokenizer compiled again.
    """

    def __init__(self, tokenizer: Any) -> None:
        self._tokenizer = tokenizer
        self._compiled: Any = None

    def __copy__(self) -> "_V1Tokenizer":
        """A tokenizer with its own settings, which shares the compiled one."""
        clone = _V1Tokenizer(copy(self._tokenizer))
        clone._compiled = self._encoder()
        return clone

    def _encoder(self) -> Any:
        if self._compiled is None:
            self._compiled = self._tokenizer.compile()
        return self._compiled

    def _settings(self) -> dict[str, Any]:
        return {"padding": self._tokenizer.padding, "truncation": self._tokenizer.truncation}

    @property
    def model(self) -> Any:
        return self._tokenizer.model

    @property
    def normalizer(self) -> Any:
        return self._tokenizer.normalizer

    @normalizer.setter
    def normalizer(self, value: Any) -> None:
        self._compiled = None
        self._tokenizer.normalizer = value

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

    def no_padding(self) -> None:
        self._tokenizer.padding = None

    def enable_truncation(self, max_length: int, **kwargs: Any) -> None:
        # 1.x can't compile a larger limit, such as the sys.maxsize some configs use for "no limit"
        self._tokenizer.truncation = Truncation(min(max_length, 2**53), **kwargs)

    def no_truncation(self) -> None:
        self._tokenizer.truncation = None

    def add_special_tokens(self, tokens: list[Any], /) -> int:
        self._compiled = None
        return self._tokenizer.add_special_tokens(tokens)

    def save(self, path: str, /) -> None:
        self._tokenizer.save(path)

    def encode(self, sequence: Any, /, *, add_special_tokens: bool = True) -> Encoding:
        return self._encoder().encode(
            sequence, add_special_tokens=add_special_tokens, **self._settings()
        )

    def encode_batch(self, inputs: Sequence[Any], /) -> list[Encoding]:
        return self._encoder().encode_batch(inputs, **self._settings())

    def encode_batch_fast(
        self, inputs: Sequence[Any], /, *, add_special_tokens: bool = True
    ) -> list[Encoding]:
        # 1.x never computes the offsets, which is all that encode_batch_fast skipped
        return self._encoder().encode_batch(
            inputs, add_special_tokens=add_special_tokens, **self._settings()
        )

    def decode(self, ids: Sequence[int], /) -> str:
        return self._encoder().decode(ids)

    def token_to_id(self, token: str, /) -> int | None:
        return self._encoder().token_to_id(token)

    def id_to_token(self, token_id: int, /) -> str | None:
        return self._encoder().id_to_token(token_id)

    def get_vocab(self) -> dict[str, int]:
        return self._encoder().get_vocab()

    def get_added_tokens_decoder(self) -> dict[int, AddedToken]:
        return self._encoder().added_tokens


def get_max_threads() -> int | None:
    """The tokenizer thread limit of this process, None on 0.x."""
    return tokenizers.get_max_threads() if TOKENIZERS_V1 else None  # type: ignore[attr-defined]


def set_max_threads(limit: int | None) -> None:
    """Limit the tokenizer threads of this process, does nothing on 0.x."""
    if TOKENIZERS_V1:
        tokenizers.set_max_threads(limit)  # type: ignore[attr-defined]


def wrap_tokenizer(tokenizer: Tokenizer) -> CompatTokenizer:
    """Give a loaded tokenizer the 0.x interface, which a 0.x tokenizer already has."""
    return _V1Tokenizer(tokenizer) if TOKENIZERS_V1 else tokenizer
