import pytest

from web.explainer.app import FIXED_CHECKPOINT, FIXED_PHOTO, create_app
from web.explainer.recognition import ExpressionRecognizer


@pytest.fixture(scope="module")
def client():
    return create_app(ExpressionRecognizer(FIXED_CHECKPOINT, "cuda:0")).test_client()


def test_page_exposes_only_the_fixed_photo(client):
    response = client.get("/")
    assert response.status_code == 200
    page = response.get_data(as_text=True)
    assert "固定输入" in page
    assert "播放 Conv 1 卷积扫描" in page
    assert 'type="file"' not in page
    assert "上传照片" not in page


def test_original_sample_photo_is_available_as_png(client):
    with client.get("/sample-photo") as response:
        assert response.status_code == 200
        assert response.mimetype == "image/png"
        assert response.data == FIXED_PHOTO.read_bytes()


@pytest.mark.parametrize(("path", "expected_status"), [
    ("/api/explore", 405),
    ("/api/analyze", 404),
    ("/api/activations/resnet18", 404),
    ("/api/activations/dan", 404),
])
def test_previous_upload_paths_do_not_accept_photos(client, path, expected_status):
    assert client.post(path, data={"photo": "replacement"}).status_code == expected_status
