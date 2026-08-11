"""
Sangraha Hub path helpers.

This project uses pan_Guru (Punjabi in Gurmukhi script) as the single
language tag. On the Hub the paths differ by subset:

  verified/pan, unverified/pan   - Gurmukhi Punjabi (ISO lang code on Hub)
  synthetic/pan_Guru             - Gurmukhi synthetic (script-tagged on Hub)

pan_Latn and plain synthetic/pan are not used.
"""
from typing import List, Tuple

SANGRAHA_HF_ID = "ai4bharat/sangraha"
VALID_SUBSETS = ("verified", "unverified", "synthetic")
DEFAULT_PUNJABI_SUBSETS = ("verified", "unverified", "synthetic")

# Canonical lang code for all processed output and CLI defaults.
GURMUKHI_LANG = "pan_Guru"

# Legacy alias: verified/unverified store Gurmukhi under plain "pan" on the Hub.
_VERIFIED_UNVERIFIED_HUB_LEAF = {
    GURMUKHI_LANG: "pan",
    "pan": "pan",  # accepted but normalized to pan_Guru in records
}


def normalize_lang(lang: str) -> str:
    """Normalize CLI lang to pan_Guru; reject non-Gurmukhi script tags."""
    key = lang.lower().replace("-", "_")
    if key in ("pan_latn", "pan-latn"):
        raise ValueError(
            "This pipeline is Gurmukhi-only (pan_Guru). "
            "pan_Latn is not supported."
        )
    if key in ("pan_guru", "pan"):
        return GURMUKHI_LANG
    raise ValueError(
        f"Unsupported lang {lang!r}. This pipeline only fetches {GURMUKHI_LANG!r}."
    )


def resolve_data_dir(subset: str, lang: str) -> str:
    """Map (subset, pan_Guru) to the HuggingFace data_dir path."""
    lang = normalize_lang(lang)
    if subset not in VALID_SUBSETS:
        raise ValueError(f"subset must be one of {VALID_SUBSETS}, got {subset!r}")

    if subset == "synthetic":
        return f"synthetic/{GURMUKHI_LANG}"

    leaf = _VERIFIED_UNVERIFIED_HUB_LEAF[GURMUKHI_LANG]
    return f"{subset}/{leaf}"


def list_hub_languages(subset: str) -> List[str]:
    """Return language directory names present under *subset* on the Hub."""
    from huggingface_hub import HfApi

    api = HfApi()
    tree = api.list_repo_tree(
        SANGRAHA_HF_ID,
        repo_type="dataset",
        path_in_repo=subset,
        recursive=False,
    )
    return sorted(getattr(x, "path", str(x)).split("/")[-1] for x in tree)


def punjabi_data_dir_exists(subset: str, lang: str = GURMUKHI_LANG) -> Tuple[bool, str]:
    """Check whether the resolved data_dir exists on the Hub."""
    data_dir = resolve_data_dir(subset, lang)
    subset_name, leaf = data_dir.split("/", 1)
    try:
        available = list_hub_languages(subset_name)
    except Exception:
        return False, data_dir
    return leaf in available, data_dir
