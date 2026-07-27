import base64

import pytest

from multillm.exceptions import InvalidRequestError
from multillm.providers._image_utils import (
    encode_image_base64,
    invalid_image_type_error,
    load_image_file,
)

PNG_BYTES = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJ"
    "AAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg=="
)


def test_load_image_file(tmp_path):
    img = tmp_path / "pic.png"
    img.write_bytes(PNG_BYTES)

    data, mime = load_image_file(str(img))
    assert data == PNG_BYTES
    assert mime == "image/png"


def test_load_image_file_jpeg_mime(tmp_path):
    img = tmp_path / "pic.JPG"
    img.write_bytes(b"fake")
    _, mime = load_image_file(str(img))
    assert mime == "image/jpeg"


def test_load_image_file_missing():
    with pytest.raises(InvalidRequestError, match="not found"):
        load_image_file("/nonexistent/pic.png")


def test_load_image_file_unsupported_format(tmp_path):
    f = tmp_path / "doc.pdf"
    f.write_bytes(b"%PDF")
    with pytest.raises(InvalidRequestError, match="Unsupported image format"):
        load_image_file(str(f))


def test_encode_image_base64(tmp_path):
    img = tmp_path / "pic.png"
    img.write_bytes(PNG_BYTES)

    b64, mime = encode_image_base64(str(img))
    assert base64.b64decode(b64) == PNG_BYTES
    assert mime == "image/png"


def test_invalid_image_type_error():
    err = invalid_image_type_error("blob")
    assert isinstance(err, InvalidRequestError)
    assert "blob" in str(err)
