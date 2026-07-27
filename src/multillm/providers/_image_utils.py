"""Shared helpers for loading local image inputs."""

import base64
import mimetypes
from pathlib import Path

from ..exceptions import InvalidRequestError

SUPPORTED_IMAGE_FORMATS = {".jpg", ".jpeg", ".png", ".gif", ".webp"}


def load_image_file(image_path: str) -> tuple[bytes, str]:
    """
    Read a local image file.

    Args:
        image_path: Path to the image file.

    Returns:
        Tuple of (raw bytes, mime type).

    Raises:
        InvalidRequestError: If the file is missing or not a supported format.
    """
    path = Path(image_path)
    if not path.exists():
        raise InvalidRequestError(f"Image file not found: {image_path}")

    if path.suffix.lower() not in SUPPORTED_IMAGE_FORMATS:
        raise InvalidRequestError(
            f"Unsupported image format '{path.suffix}'. "
            f"Supported: {', '.join(sorted(SUPPORTED_IMAGE_FORMATS))}"
        )

    mime_type, _ = mimetypes.guess_type(path.name)
    return path.read_bytes(), mime_type or "image/jpeg"


def encode_image_base64(image_path: str) -> tuple[str, str]:
    """Read a local image file and return (base64 data, mime type)."""
    data, mime_type = load_image_file(image_path)
    return base64.b64encode(data).decode("utf-8"), mime_type


def invalid_image_type_error(image_type: str) -> InvalidRequestError:
    return InvalidRequestError(
        f"Invalid image_type '{image_type}'. Must be 'url' or 'path'."
    )
