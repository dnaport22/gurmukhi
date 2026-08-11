"""Hugging Face download acceleration helpers."""
import os


def enable_hf_transfer() -> bool:
    """
    Turn on hf_transfer for faster Hub downloads when the package is installed.
    Returns True if enabled.
    """
    try:
        import hf_transfer  # noqa: F401
    except ImportError:
        return False
    os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"
    return True
