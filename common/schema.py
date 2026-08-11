"""
Uniform record schema.

Every source fetcher must yield records in this exact shape so downstream
cleaning, dedup and BPE-training code never has to know which source a
document came from.
"""
from dataclasses import dataclass, field, asdict
from typing import Any, Dict, Optional


@dataclass
class CorpusRecord:
    id: str                    # globally unique id: "<source>:<subset>:<doc_id>"
    text: str                  # raw (or lightly cleaned) document text
    source: str                # e.g. "sangraha"
    subset: str                # e.g. "verified", "unverified"
    lang: str = "pan"          # ISO-ish language code used by the source
    script: str = "guru"       # "guru" = Gurmukhi, "shah" = Shahmukhi/Arabic, "latn" = Romanized
    n_chars: int = 0
    gurmukhi_ratio: float = 0.0
    meta: Dict[str, Any] = field(default_factory=dict)

    def to_json(self) -> Dict[str, Any]:
        return asdict(self)


REQUIRED_FIELDS = ("id", "text", "source", "subset", "lang", "script")


def validate_record(rec: Dict[str, Any]) -> None:
    missing = [f for f in REQUIRED_FIELDS if f not in rec]
    if missing:
        raise ValueError(f"record missing required fields: {missing}")
    if not isinstance(rec["text"], str) or not rec["text"].strip():
        raise ValueError(f"record {rec.get('id')} has empty/invalid text")
