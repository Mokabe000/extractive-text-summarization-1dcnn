"""Construction du vocabulaire (mot <-> indice, <PAD>, <UNK>)."""
from .builder import (
    PAD, UNK, PAD_IDX, UNK_IDX, MAX_WORDS,
    build_vocab, encode, unk_rate,
)
 
__all__ = [
    "PAD", "UNK", "PAD_IDX", "UNK_IDX", "MAX_WORDS",
    "build_vocab", "encode", "unk_rate",
]
 

