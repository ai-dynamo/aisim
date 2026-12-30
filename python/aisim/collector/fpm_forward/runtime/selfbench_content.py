# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# The text recipe (conversation_texts), the text chain (TextChain) and the dataset of a text run (resolve_dataset,
# with the default address and its pinned digest) follow _kvwarm_load_texts, _kvwarm_chain_token_ids and
# _kvwarm_resolve_dataset of ai-dynamo/dynamo (Apache-2.0, https://github.com/ai-dynamo/dynamo),
# components/src/dynamo/vllm/instrumented_scheduler.py at b20fe6fe94021b854597965c7305931175e8f482. See
# THIRD_PARTY_NOTICES.md.

"""Content of the self-benchmark that every backend can use: token streams, the text pool and its chains, and the
texts and the dataset of a text run.

This module runs inside the pod, where AISim is not installed: standard library only and, of the folder, the
contract module, for the reason words of a dataset.

    TokenStream          a deterministic stream of token ids in a range, from a key
    stream_key           the key of a stream or a chain, from its kind and its parts
    check_token_range    the range of token ids a plan and a pool can use
    TextPool             the tokenized conversations of a dataset
    TextChain            one chain of pool conversations in a seeded order, each used at most once
    SlotSequence         the lazily grown token sequence of one slot
    conversation_texts   the texts of the conversations of a ShareGPT-style dataset that a run keeps
    dataset_address_secret  the form in which the address of a dataset could carry a secret
    resolve_dataset      the local file of the dataset of a run, fetched once and held to its digest
    load_dataset         the texts of that file and the record of the dataset that a result carries

Which prompts a run sends, and how many of their tokens an engine finds in its cache, is the backend's.

No upstream function or block of source is copied. What follows Dynamo is named in the header of this file and
recorded in THIRD_PARTY_NOTICES.md.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import secrets
import struct
import tempfile
from array import array
from collections.abc import Callable, Iterable, Mapping

if __package__:
    # On the collector host this file is a module of a package, and so are the modules beside it.
    from . import selfbench_contract as contract
else:
    # In the pod the files of this folder are staged flat and the folder is on ``sys.path``.
    import selfbench_contract as contract

# The text recipe of ``conversation_texts``. Both values are Dynamo's (_kvwarm_load_texts, in the file and at
# the revision the header of this file names): a text below 64 characters is dropped, and the kept half of the
# conversations is recorded under the name "conversation_sha256_even".
MIN_TEXT_CHARACTERS = 64


COLLECTION_POOL = "conversation_sha256_even"


WORD_SPACE = 2**32


_BLOCK_WORDS = struct.Struct(">8I")  # one SHA-256 digest as eight big-endian unsigned 32-bit words


def conversation_texts(records: object) -> list[str]:
    """Turn the parsed records of a ShareGPT-style dataset into the texts a text pool is tokenized from.

    ``records`` is the list a JSON parser returns for the dataset file: one mapping per conversation, whose
    key ``conversations`` holds the turns, each a mapping with the text of the turn under ``value``. This is
    the recipe of Dynamo's vLLM self-benchmark (``_kvwarm_load_texts``, in the file and at the revision the
    header of this file names), so that both producers keep the same conversations of a dataset:

    * the text of a record is the ``value`` of its turns that have one, as ``str``, joined with ``"\\n"``; a
      record without turns, and a turn without a value, add nothing. No other key is read, so a text holds
      no role name and no chat template;
    * a text shorter than ``MIN_TEXT_CHARACTERS`` characters is dropped;
    * a text is kept when the first byte of the SHA-256 of its UTF-8 form (characters that cannot be encoded
      are left out of the hashed bytes) is even. The other half is the one Dynamo reserves for evaluation.

    The kept texts are returned in the order of the records. Records that are not a list raise ``ValueError``.
    A record that is not a mapping, turns that are not a list (a false value such as ``None``, ``0``, ``""`` or
    ``{}`` counts as no turns, as in Dynamo) and a turn that is not a mapping raise ``ValueError`` naming the
    first bad record. Dynamo's loop raises ``AttributeError`` or ``TypeError`` for the same inputs, with one
    exception: given an empty JSON object or an empty JSON string in the place of the list it returns no text,
    where this function raises. An empty result is legal: the caller decides what a dataset without a kept
    text means.
    """
    if not isinstance(records, list):
        raise ValueError(f"the dataset must be a list of records, got {type(records).__name__}")
    texts: list[str] = []
    for index, record in enumerate(records):
        if not isinstance(record, Mapping):
            raise ValueError(f"record {index} of the dataset must be a mapping, got {type(record).__name__}")
        turns = record.get("conversations") or []
        if not isinstance(turns, list | tuple):
            raise ValueError(
                f"record {index} of the dataset: 'conversations' must be a list of turns, got {type(turns).__name__}"
            )
        values: list[str] = []
        for position, turn in enumerate(turns):
            if not isinstance(turn, Mapping):
                raise ValueError(
                    f"record {index} of the dataset: turn {position} must be a mapping, got {type(turn).__name__}"
                )
            value = turn.get("value")
            if value:
                values.append(str(value))
        text = "\n".join(values)
        if len(text) < MIN_TEXT_CHARACTERS:
            continue
        if hashlib.sha256(text.encode("utf-8", "ignore")).digest()[0] % 2 == 0:
            texts.append(text)
    return texts


class TokenStream:
    """One SHA-256 counter-mode stream of token ids, uniform over the token range.

    The ``i``-th token of a stream is fixed by its key: words left over from a block stay with the stream,
    so it does not matter in how many calls the tokens are taken.
    """

    __slots__ = ("_accept_below", "_block", "_key_prefix", "_pending", "_token_low", "_vocab_size")

    def __init__(self, key_prefix: str, token_low: int, vocab_size: int) -> None:
        self._key_prefix = key_prefix
        self._token_low = token_low
        self._vocab_size = vocab_size
        # Rejection sampling: 2**32 is not a multiple of most vocabulary sizes, so "word % vocab_size" alone
        # would favour low ids. Words at or above the largest multiple of vocab_size are skipped.
        self._accept_below = WORD_SPACE // vocab_size * vocab_size
        self._block = 0
        self._pending: list[int] = []

    def take(self, count: int) -> list[int]:
        """Return the next ``count`` tokens of the stream."""
        tokens = self._pending
        key_prefix = self._key_prefix
        token_low = self._token_low
        vocab_size = self._vocab_size
        accept_below = self._accept_below
        block = self._block
        while len(tokens) < count:
            digest = hashlib.sha256(f"{key_prefix}{block}".encode()).digest()
            block += 1
            tokens.extend(
                [token_low + word % vocab_size for word in _BLOCK_WORDS.unpack(digest) if word < accept_below]
            )
        self._block = block
        self._pending = tokens[count:]
        return tokens[:count]


# ---------------------------------------------------------------------------------------------------------------
# The text pool, the chains of a pool and the token sequence of a slot
# ---------------------------------------------------------------------------------------------------------------

# Slot sequences and pool conversations are kept as array("I"). Token ids go up to 2**32 - 1, so the item must
# hold 32 bits.
if array("I").itemsize < 4:
    raise RuntimeError('selfbench_content needs array("I") items of at least 32 bits on this platform')


def _check_int(name: str, value: object, minimum: int) -> None:
    """Raise unless ``value`` is a plain int (not a bool, not a subclass) and at least ``minimum``."""
    if type(value) is not int:
        raise TypeError(f"{name} must be an int, got {type(value).__name__}: {value!r}")
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value}")


def check_token_range(token_low: object, token_high: object, min_ids: int) -> None:
    """Raise unless ``[token_low, token_high)`` is a range a plan and a pool can use.

    The bounds are plain ints with ``0 <= token_low < token_high <= 2**32``, and the range holds at least
    ``min_ids`` ids, the number the backend needs for the ids it allocates.
    """
    _check_int("token_low", token_low, 0)
    _check_int("token_high", token_high, 0)
    if token_high > WORD_SPACE:
        raise ValueError(f"token_high must be <= 2**32 (ids are stored in 32 bits), got {token_high}")
    if token_high - token_low < min_ids:
        raise ValueError(
            f"the token range [{token_low}, {token_high}) must hold at least {min_ids} ids, "
            f"got {token_high - token_low}"
        )


def stream_key(kind: str, parts: tuple[int, ...]) -> str:
    """The key of a stream or a chain as it stands in the hashed text: the kind and the parts, colon-separated."""
    return ":".join([kind, *(str(part) for part in parts)])


class TextPool:
    """Tokenized conversations of a dataset, for the text chains of a content plan.

    ``conversations`` is an iterable with one list (or tuple, or ``array``) of token ids per conversation, in
    the order of the texts they were tokenized from. ``[token_low, token_high)`` is the range of ids the pool
    keeps, validated by ``check_token_range`` with ``min_ids``, as a plan validates its token range. It is not
    the token range of a plan: a plan takes a pool whose range holds its own, and the range of a pool is
    usually wider, because a text keeps the special and added ids its tokenizer gave it. The caller gives the
    ids the served model counts.

    Every id must be a plain ``int`` (``TypeError`` otherwise). An id outside the range is dropped and counted
    in ``dropped_tokens``: with the caller's range that is an id the model does not have. A conversation that
    keeps no id is dropped and counted in ``dropped_conversations``. Nothing else is changed: the kept ids
    keep their order.

    ``add`` appends further conversations by the same rules, so that a caller can build the pool in batches
    and stop when it is large enough. A pool without any conversation can be built; a plan refuses it. The
    first plan built on a pool freezes it (``freeze``), because the content of a chain is a function of the
    pool: ``add`` then raises ``RuntimeError``. A call that raises changes no state.

    The ids are kept as ``array("I")``, four bytes per token.
    """

    __slots__ = (
        "_conversations",
        "_dropped_conversations",
        "_dropped_tokens",
        "_frozen",
        "_token_high",
        "_token_low",
        "_tokens",
    )

    def __init__(self, conversations: Iterable[object], token_low: int, token_high: int, *, min_ids: int) -> None:
        check_token_range(token_low, token_high, min_ids)
        self._token_low = token_low
        self._token_high = token_high
        self._conversations: list[array] = []
        self._tokens = 0
        self._dropped_tokens = 0
        self._dropped_conversations = 0
        self._frozen = False
        self.add(conversations)

    @property
    def token_low(self) -> int:
        return self._token_low

    @property
    def token_high(self) -> int:
        return self._token_high

    @property
    def conversations(self) -> int:
        """The number of conversations kept."""
        return len(self._conversations)

    @property
    def tokens(self) -> int:
        """The number of token ids kept, over all conversations: what one text chain can give."""
        return self._tokens

    @property
    def dropped_tokens(self) -> int:
        """The number of token ids that lay outside the range and were left out."""
        return self._dropped_tokens

    @property
    def dropped_conversations(self) -> int:
        """The number of conversations that kept no token id and were left out."""
        return self._dropped_conversations

    @property
    def frozen(self) -> bool:
        """Whether a plan was built on the pool, after which nothing can be added."""
        return self._frozen

    def conversation(self, index: int) -> array:
        """The ids of the kept conversation ``index``, as the stored ``array("I")``: the caller does not change it."""
        _check_int("index", index, 0)
        if index >= len(self._conversations):
            raise ValueError(f"index must be < {len(self._conversations)}, the number of conversations, got {index}")
        return self._conversations[index]

    def add(self, conversations: Iterable[object]) -> None:
        """Append conversations, filtered and counted as the class docstring says."""
        if self._frozen:
            raise RuntimeError(
                "the text pool is frozen: a ContentPlan was built on it, and its chains are a function of the pool"
            )
        try:
            iterator = iter(conversations)
        except TypeError:
            raise TypeError(
                f"conversations must be an iterable of lists of token ids, got {type(conversations).__name__}"
            ) from None
        token_low, token_high = self._token_low, self._token_high
        kept_conversations: list[array] = []
        kept_tokens = 0
        dropped_tokens = 0
        dropped_conversations = 0
        for position, ids in enumerate(iterator):
            if not isinstance(ids, list | tuple | array):
                raise TypeError(f"conversations[{position}] must be a list of token ids, got {type(ids).__name__}")
            # One pass in C over the types; only a conversation that fails it is searched for the bad id.
            if not set(map(type, ids)) <= {int}:
                bad = next(token for token in ids if type(token) is not int)
                raise TypeError(
                    f"conversations[{position}] holds a token id that is not an int: {type(bad).__name__}: {bad!r}"
                )
            kept = array("I", [token for token in ids if token_low <= token < token_high])
            dropped_tokens += len(ids) - len(kept)
            if kept:
                kept_conversations.append(kept)
                kept_tokens += len(kept)
            else:
                dropped_conversations += 1
        # The iterable ran code of the caller, which may have built a plan on the pool meanwhile.
        if self._frozen:
            raise RuntimeError(
                "the text pool is frozen: a ContentPlan was built on it while the conversations were read"
            )
        # Everything was checked: the pool changes only now, so a refused call leaves it as it was.
        self._conversations.extend(kept_conversations)
        self._tokens += kept_tokens
        self._dropped_tokens += dropped_tokens
        self._dropped_conversations += dropped_conversations

    def freeze(self) -> None:
        """Refuse every later ``add``. A content plan calls this when it is built on the pool."""
        self._frozen = True


# How the message begins when a text chain has used every conversation of the pool. A caller that words the
# failure of a run for it tells it by these words.
POOL_EXHAUSTED = "text pool exhausted"


def check_chain_tokens(key: str, total: int, pool: TextPool) -> None:
    """Raise unless a text chain can give ``total`` tokens in all.

    A chain uses every conversation of the pool at most once, so it holds exactly ``pool.tokens`` tokens.
    The comparison needs no draw, which lets a caller check before it changes any state.
    """
    if total > pool.tokens:
        raise ValueError(
            f"{POOL_EXHAUSTED}: the chain {key} needs {total} tokens, but a chain uses each conversation once "
            f"and the pool holds {pool.tokens} tokens in {pool.conversations} conversations"
        )


class TextChain:
    """One chain of pool conversations: whole conversations in a seeded order, each at most once.

    The order is drawn from a ``TokenStream`` over the conversation indices ``[0, pool.conversations)``, with
    the same counter construction and rejection sampling as a stream of token ids; an index that was drawn
    before is skipped. The ``i``-th token of a chain is fixed by its key and the pool: tokens left over from
    a conversation stay with the chain, so it does not matter in how many calls the tokens are taken.

    This is the construction of Dynamo's ``_kvwarm_chain_token_ids`` (in the file and at the revision the
    header of this file names), which shuffles the conversations once per chain with ``random.Random``.
    Drawing indices uniformly and skipping the used ones gives every order the same weight, as a shuffle
    does, from a stream that is the same on every Python version.
    """

    __slots__ = ("_conversation", "_given", "_indices", "_key", "_offset", "_pool", "_used")

    def __init__(self, key_prefix: str, key: str, pool: TextPool) -> None:
        self._indices = TokenStream(key_prefix, 0, pool.conversations)
        self._key = key
        self._pool = pool
        self._used: set[int] = set()
        # The conversation the chain is in and how many of its tokens were given. The chain keeps the pool's
        # own array and a position, not a copy: a run can hold thousands of chains.
        self._conversation = array("I")
        self._offset = 0
        self._given = 0

    def take(self, count: int) -> list[int]:
        """Return the next ``count`` tokens of the chain, or raise ``ValueError`` and change nothing.

        A pool that no longer holds the tokens it counted raises ``RuntimeError``; the chain is then of no use.
        """
        # Checked before anything is drawn. Past this line the conversations not yet used hold at least the
        # tokens still missing, so the search for an unused index below always ends, as long as nobody changed
        # a stored array of the pool (see the check in the loop).
        check_chain_tokens(self._key, self._given + count, self._pool)
        tokens: list[int] = []
        while len(tokens) < count:
            if self._offset == len(self._conversation):
                if len(self._used) >= self._pool.conversations:
                    # Not reached while the pool holds the tokens it counted. ``TextPool.conversation`` hands
                    # out the stored arrays, and after a caller shortened one the search below would never end.
                    raise RuntimeError(
                        f"the text pool no longer holds the {self._pool.tokens} tokens it counted: the chain "
                        f"{self._key} used every conversation and is {count - len(tokens)} token(s) short"
                    )
                index = self._indices.take(1)[0]
                while index in self._used:
                    index = self._indices.take(1)[0]
                self._used.add(index)
                self._conversation = self._pool.conversation(index)
                self._offset = 0
            part = self._conversation[self._offset : self._offset + count - len(tokens)]
            tokens.extend(part)
            self._offset += len(part)
        self._given += count
        return tokens


class SlotSequence:
    """The lazily grown token sequence of one ``(rank, slot)``."""

    __slots__ = ("stream", "tokens")

    def __init__(self, first_token: int, stream: TokenStream | TextChain) -> None:
        # array("I") holds 4 bytes per token. One slot can grow up to the engine's input limit (tens of
        # thousands of tokens) and a run can use thousands of slots, which is too much for lists of Python
        # ints.
        self.tokens = array("I", [first_token])
        self.stream = stream


# ---------------------------------------------------------------------------------------------------------------
# The dataset of a text run
# ---------------------------------------------------------------------------------------------------------------

# The reasons with which a dataset ends a run: the words of the contract.
DATASET_UNAVAILABLE = contract.REASON_DATASET_UNAVAILABLE
DATASET_DIGEST_MISMATCH = contract.REASON_DATASET_DIGEST_MISMATCH
DATASET_EMPTY = contract.REASON_DATASET_EMPTY


# The default dataset and its pinned digest, with the values of Dynamo's ``_KVWARM_DEFAULT_DATASET_URL`` and
# ``_KVWARM_DEFAULT_DATASET_SHA256`` (in the file and at the revision the header of this file names).
DEFAULT_DATASET_URI = (
    "https://huggingface.co/datasets/anon8231489123/ShareGPT_Vicuna_unfiltered/resolve/main/"
    "ShareGPT_V3_unfiltered_cleaned_split.json"
)


DEFAULT_DATASET_SHA256 = "35f0e213ce091ed9b9af2a1f0755e9d39f9ccec34ab281cd4ca60d70f6479ba4"


# The cache folder of a fetched dataset when the caller names none: a folder of this name beside the folder
# ``HF_HOME`` names, and without ``HF_HOME`` the fixed folder. Both are Dynamo's (``_kvwarm_resolve_dataset``).
# The name is also the prefix of the fresh private folder ``dataset_cache_folder`` falls back to.
DATASET_CACHE_FOLDER_NAME = "fpm_datasets"


DEFAULT_DATASET_CACHE_DIR = "/tmp/fpm_datasets"


# Where the fresh private folder is made when the caller names no folder for temporary files.
DEFAULT_TEMP_ROOT = "/tmp"


# The name of the cached file of an address whose path names no file. Dynamo's.
DEFAULT_DATASET_FILE_NAME = "kvwarm_dataset.json"


# A file is hashed, and a download written, in pieces of this size.
FILE_PIECE_BYTES = 1 << 20


class DatasetError(Exception):
    """The dataset of a text run cannot be used.

    ``reason`` is the failure reason of the run: ``DATASET_UNAVAILABLE``, ``DATASET_DIGEST_MISMATCH`` or
    ``DATASET_EMPTY``. ``detail`` says on one line what happened, and is the text of the exception.
    """

    def __init__(self, reason: str, detail: str) -> None:
        super().__init__(detail)
        self.reason = reason
        self.detail = detail


def _described(error: BaseException) -> str:
    """The class and the text of an exception on one line."""
    return f"{type(error).__name__}: {' '.join(str(error).split())}"


def _optional_text(name: str, value: object) -> str | None:
    """``value`` when it is None or a ``str`` that is not empty, the two forms a request gives a dataset value."""
    if value is None:
        return None
    if type(value) is not str:
        raise TypeError(f"{name} must be a str or None, got {type(value).__name__}: {value!r}")
    if not value:
        raise ValueError(f"{name} must not be empty; None stands for the default")
    return value


def dataset_uri(uri: str | None) -> str:
    """The dataset a request names: ``uri``, or ``DEFAULT_DATASET_URI`` for None."""
    return _optional_text("uri", uri) or DEFAULT_DATASET_URI


def dataset_is_remote(uri: str | None) -> bool:
    """Whether the dataset is fetched: its address starts with ``http://`` or ``https://``. Anything else is a path."""
    return dataset_uri(uri).startswith(("http://", "https://"))


def shown_dataset_uri(uri: str | None) -> str:
    """The address of the dataset as it is recorded and printed: without its query string.

    A signed address carries its token there, and the record of the dataset goes into every result file. The
    name of the cached file leaves the query string out in the same way. The download uses the whole address.
    """
    return dataset_uri(uri).split("?")[0]


# The three forms in which ``content.dataset.uri`` could carry a secret (``dataset_address_secret``).
ADDRESS_AFTER_WHITE_SPACE = "white_space"
ADDRESS_WITH_QUERY = "query"
ADDRESS_WITH_USER = "user"
_SCHEME = re.compile(r"[A-Za-z][A-Za-z0-9+.-]*://")


def dataset_address_secret(value: str | None) -> str | None:
    """The form in which the address of a dataset could carry a secret, or None: one of the three words above.

    The request of a cell holds the address in clear, and every result holds the request it answers. So an
    address with a scheme is not taken in the two forms that carry a secret: a query string, and user
    information in the authority, which is the text between "://" and the next "/", "?" or "#". With both,
    the query string is named. A value without a scheme is a path, and a "?" in it is part of a name. A
    value that starts with white space is not taken whatever follows: an address behind it would be read as
    a path, and its secret would stand in the request all the same.

    Every launch holds its request to this before a file is written (selfbench_driver.py
    ``dataset_address_problem``), so a launcher that is started by hand takes no other address than a cell.
    A collector that takes the address from its operator holds it to the same rule when it plans a campaign
    (sglang_backend.py ``_dataset_address_entry``).
    """
    if value is None:
        return None
    if value != value.lstrip():
        return ADDRESS_AFTER_WHITE_SPACE
    scheme = _SCHEME.match(value)
    if scheme is None:
        return None
    rest = value[scheme.end() :]
    if "?" in rest:
        return ADDRESS_WITH_QUERY
    if "@" in re.split(r"[/?#]", rest, maxsplit=1)[0]:
        return ADDRESS_WITH_USER
    return None


def expected_dataset_sha256(uri: str | None, sha256: str | None) -> str | None:
    """The digest the dataset file must have, or None when nothing is expected of it.

    A given digest is the one. Without it the default dataset has its pinned digest
    (``DEFAULT_DATASET_SHA256``), whether ``uri`` is None or spells the default address out, and any other
    dataset has none.
    """
    given = _optional_text("sha256", sha256)
    if given is not None:
        return given
    return DEFAULT_DATASET_SHA256 if dataset_uri(uri) == DEFAULT_DATASET_URI else None


def dataset_cache_candidate(cache_dir: str | None, hf_home: str | None) -> str:
    """The cache folder the rule of ``dataset_cache_folder`` names first, as an absolute path. Nothing is made.

    The given folder; without it ``fpm_datasets`` beside the folder ``hf_home`` names; without both
    ``DEFAULT_DATASET_CACHE_DIR``. ``dataset_cache_folder`` returns another folder in one case only: the
    folder beside ``hf_home`` cannot be made or written.
    """
    given = _optional_text("cache_dir", cache_dir)
    if given is not None:
        return os.path.abspath(given)
    if hf_home:
        # The lexical parent, as Dynamo joins it: a symbolic link named by HF_HOME is not followed.
        return os.path.abspath(os.path.join(hf_home, os.pardir, DATASET_CACHE_FOLDER_NAME))
    return os.path.abspath(DEFAULT_DATASET_CACHE_DIR)


def _is_writable_folder(folder: str) -> bool:
    """Make ``folder`` with its parents when it is not there; True when it then is a folder that can be written.

    The test of AISim's run script for the same folder (src/aisim/generator/builders/fpm_builder.py,
    ``_fpm_writable_dir``): the folder exists and may be written and entered.
    """
    try:
        os.makedirs(folder, exist_ok=True)
    except (OSError, ValueError):
        return False
    return os.path.isdir(folder) and os.access(folder, os.W_OK | os.X_OK)


def dataset_cache_folder(cache_dir: str | None, hf_home: str | None, temp_root: str | None) -> str:
    """Choose the folder a fetched dataset is cached in, and return it as an absolute path.

    ``cache_dir`` is ``content.dataset.cache_dir`` of the request, ``hf_home`` the value of ``HF_HOME`` in the
    pod (the model cache of the launch) and ``temp_root`` the value of ``TMPDIR``; None or an empty value of
    the last two means that the variable is not set. The module reads no variable itself.

    1. A given ``cache_dir`` is the folder, whatever else is set. It is not made here.
    2. Without it and with ``hf_home``: ``fpm_datasets`` beside the folder ``hf_home`` names, when it can be
       made and written. It is made here: whether it can be written shows only once it is there.
    3. When that folder cannot be made or written: a fresh private folder ``fpm_datasets.<random>`` under
       ``temp_root``, or under ``DEFAULT_TEMP_ROOT`` without one (``tempfile.mkdtemp``, which makes it for
       this user alone). Every call makes a folder of its own, so a caller asks once for a run. A fixed name
       under a shared folder is not used: another user could have made it, and it could hold the file of
       another run.
    4. Without ``cache_dir`` and without ``hf_home``: ``DEFAULT_DATASET_CACHE_DIR``, as in Dynamo. It is not
       made here.

    AISim's run script makes the same choice for a launch whose engine takes the folder from a variable
    (``_fpm_writable_dir`` and ``_fpm_scratch_dir`` in src/aisim/generator/builders/fpm_builder.py). This
    function reads no variable: a pod chooses by its request and these two values alone.

    ``DatasetError`` with ``DATASET_UNAVAILABLE`` when the fresh folder cannot be made.
    """
    candidate = dataset_cache_candidate(cache_dir, hf_home)
    if cache_dir is not None or not hf_home or _is_writable_folder(candidate):
        return candidate
    root = temp_root or DEFAULT_TEMP_ROOT
    try:
        return os.path.abspath(tempfile.mkdtemp(prefix=f"{DATASET_CACHE_FOLDER_NAME}.", dir=root))
    except (OSError, ValueError) as error:
        raise DatasetError(
            DATASET_UNAVAILABLE,
            f"the cache folder {candidate} cannot be made or written, and no folder can be made under {root}: "
            f"{_described(error)}",
        ) from error


def _cache_file_name(uri: str) -> str:
    """The name of the cached file of an address: the last part of its path, without the query string."""
    return os.path.basename(uri.split("?")[0]) or DEFAULT_DATASET_FILE_NAME


def dataset_file(uri: str | None, cache_dir: str | None, hf_home: str | None) -> str:
    """The file the dataset is read from: the local file, or the place of its address in the cache folder.

    The place is the one in ``dataset_cache_candidate``; a local path is returned as it was given. Nothing
    is made, looked for or fetched, so a caller can hold the path against the files of its own before
    anything is written. When ``dataset_cache_folder`` falls back to a fresh folder the file lies there, and
    the record of ``resolve_dataset`` says where.
    """
    spec = dataset_uri(uri)
    if not dataset_is_remote(spec):
        return spec
    return os.path.join(dataset_cache_candidate(cache_dir, hf_home), _cache_file_name(spec))


def _sha256_of_file(path: str) -> str:
    """The SHA-256 of a file as hex digits, read piece by piece."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while True:
            piece = handle.read(FILE_PIECE_BYTES)
            if not piece:
                return digest.hexdigest()
            digest.update(piece)


def _checked_sha256(path: str, expected: str | None, what: str) -> str:
    """Hash ``path`` and return the digest; ``DATASET_DIGEST_MISMATCH`` when another one is expected."""
    digest = _sha256_of_file(path)
    if expected is not None and digest != expected:
        raise DatasetError(DATASET_DIGEST_MISMATCH, f"{what} {path} has the SHA-256 {digest}, expected {expected}")
    return digest


def resolve_dataset(
    uri: str | None,
    sha256: str | None,
    cache_dir: str | None,
    *,
    hf_home: str | None,
    temp_root: str | None,
    fetch: Callable[[str, str], object],
) -> dict:
    """Find the dataset file of a text run, fetch it when it is not there, and hash it.

    ``uri``, ``sha256`` and ``cache_dir`` are the three values of ``content.dataset`` of the request, each None
    or text. ``hf_home`` and ``temp_root`` are what ``dataset_cache_folder`` takes. ``fetch(address, target)``
    writes what the address serves into the file ``target``, which does not exist before the call, and raises
    when it cannot; it is called at most once, with the whole address, and only for an address whose file is
    not in the cache folder. What it returns is not read.

    Returns ``{"path", "sha256", "url", "downloaded", "cache_dir"}``: the file, its digest, the address
    without its query string (None for a local file), whether this call fetched it, and the cache folder
    that was used (None for a local file).

    - A local file must exist. It is hashed, and compared with the expected digest when there is one.
    - An address is looked for in the cache folder under the last part of its path. A file that is there is
      hashed and compared; one with another digest is neither deleted nor fetched again.
    - Otherwise ``fetch`` writes into ``<file>.<pid>.<random>.part`` beside the place, the part is hashed and
      compared, and then moved into place, which is atomic: several launchers may fetch the same file into
      one folder at once. A part with another digest is deleted, and so is the part of a download that
      raised, also when what it raised is a stop of the process, which passes through.

    ``DatasetError``: ``DATASET_DIGEST_MISMATCH`` for a digest other than the expected one, and
    ``DATASET_UNAVAILABLE`` for a missing file, a folder that cannot be made or written, an ``OSError`` or a
    ``ValueError`` of a file operation, and any ``Exception`` ``fetch`` raises.
    """
    spec = dataset_uri(uri)
    expected = expected_dataset_sha256(uri, sha256)
    if not dataset_is_remote(spec):
        try:
            if not os.path.isfile(spec):
                raise DatasetError(DATASET_UNAVAILABLE, f"the dataset path {spec} is not an existing file")
            digest = _checked_sha256(spec, expected, "the dataset file")
        except (OSError, ValueError) as error:
            raise DatasetError(DATASET_UNAVAILABLE, _described(error)) from error
        return {"path": spec, "sha256": digest, "url": None, "downloaded": False, "cache_dir": None}
    folder = dataset_cache_folder(cache_dir, hf_home, temp_root)
    cached = os.path.join(folder, _cache_file_name(spec))
    record = {"path": cached, "sha256": None, "url": shown_dataset_uri(spec), "downloaded": False, "cache_dir": folder}
    try:
        os.makedirs(folder, exist_ok=True)
        if os.path.exists(cached):
            record["sha256"] = _checked_sha256(cached, expected, "the cached dataset file")
            return record
        part = f"{cached}.{os.getpid()}.{secrets.token_hex(8)}.part"
        try:
            try:
                fetch(spec, part)
            except Exception as error:
                raise DatasetError(DATASET_UNAVAILABLE, _described(error)) from error
            record["sha256"] = _checked_sha256(part, expected, "the downloaded dataset file")
            os.replace(part, cached)
        except BaseException:
            try:
                os.unlink(part)
            except FileNotFoundError:
                pass
            raise
        record["downloaded"] = True
        return record
    except (OSError, ValueError) as error:
        raise DatasetError(DATASET_UNAVAILABLE, _described(error)) from error


def load_dataset(
    uri: str | None,
    sha256: str | None,
    cache_dir: str | None,
    *,
    hf_home: str | None,
    temp_root: str | None,
    fetch: Callable[[str, str], object],
) -> tuple[dict, list[str]]:
    """The record of the dataset of a text run and its texts. The arguments are those of ``resolve_dataset``.

    The file is found and hashed (``resolve_dataset``), read whole and parsed as JSON, and its texts are taken
    by ``conversation_texts``. The bytes that are parsed are hashed once more. When they are not the ones
    that were hashed first, the call fails with ``DATASET_UNAVAILABLE``: another launcher may have put a file
    of its own in the place since. So the digest of the record is the digest of the bytes the texts were
    read from, also where no digest was expected.

    The record has the four keys Dynamo writes into its ``kvwarm`` block (``path``, ``sha256``,
    ``collection_pool`` and ``conversations``, the number of kept texts) and three more: ``url``,
    ``downloaded`` and ``cache_dir`` of ``resolve_dataset``.

    ``DatasetError``: what ``resolve_dataset`` raises; ``DATASET_UNAVAILABLE`` for a file that changed, that
    cannot be read, that is not UTF-8 or not JSON, or whose records the recipe refuses; ``DATASET_EMPTY``
    for a file that gives no text.
    """
    resolved = resolve_dataset(uri, sha256, cache_dir, hf_home=hf_home, temp_root=temp_root, fetch=fetch)
    path = resolved["path"]
    try:
        with open(path, "rb") as handle:
            raw = handle.read()
        digest = hashlib.sha256(raw).hexdigest()
        if digest != resolved["sha256"]:
            raise DatasetError(
                DATASET_UNAVAILABLE,
                f"{path} changed while it was read: its SHA-256 was {resolved['sha256']} and is now {digest}",
            )
        text = raw.decode("utf-8")
        del raw
        records = json.loads(text)
        del text
        texts = conversation_texts(records)
    except (OSError, ValueError) as error:
        raise DatasetError(DATASET_UNAVAILABLE, f"{path}: {_described(error)}") from error
    if not texts:
        raise DatasetError(
            DATASET_EMPTY, f"the dataset {path} gives no text: no record has a text that the recipe keeps"
        )
    record = {
        "path": path,
        "sha256": resolved["sha256"],
        "collection_pool": COLLECTION_POOL,
        "conversations": len(texts),
        "url": resolved["url"],
        "downloaded": resolved["downloaded"],
        "cache_dir": resolved["cache_dir"],
    }
    return record, texts
