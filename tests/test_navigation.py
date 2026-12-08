from io import BytesIO

from PIL import Image

from web.expression.app import create_app as create_expression_app
from web.explainer.app import create_app as create_explainer_app


def test_combined_pages_share_navigation_and_keep_their_own_assets():
    app = create_explainer_app(
        object(), object(), expression_app=create_expression_app(),
    )
    client = app.test_client()

    for path in ("/", "/dan", "/expression/"):
        response = client.get(path)
        assert response.status_code == 200
        page = response.get_data(as_text=True)
        header = page.split('<header class="topbar">', 1)[1].split("</header>", 1)[0]
        assert '<nav aria-label="站点导航"' in header
        assert 'class="site-sidebar"' not in page
        assert page.count('aria-current="page"') == 1
        assert f'href="{path}" aria-current="page"' in page
        for destination in ("/", "/dan", "/expression/"):
            assert f'href="{destination}"' in page
        assert 'href="/static/site-navigation.css"' in page

    classifier_page = client.get("/expression/").get_data(as_text=True)
    assert 'src="/expression/static/app.js"' in classifier_page
    assert 'data-predict-api="/expression/api/predict"' in classifier_page
    assert client.get("/static/site-navigation.css").status_code == 200
    assert client.get("/expression/static/app.js").status_code == 200
    assert client.get("/sample-photo").status_code == 200


def test_mounted_prediction_receives_uploads_under_its_own_prefix():
    class Detector:
        def predict(self, image):
            assert image.size == (80, 60)
            return [], 0

    expression_app = create_expression_app(Detector())
    client = create_explainer_app(object(), object(), expression_app=expression_app).test_client()
    photo = BytesIO()
    Image.new("RGB", (80, 60), "white").save(photo, format="PNG")
    photo.seek(0)

    response = client.post("/expression/api/predict", data={"photo": (photo, "photo.png")})
    assert response.status_code == 200
    assert response.get_json()["detected_count"] == 0
    assert response.headers["Cache-Control"] == "no-store"
    assert client.post("/api/predict").status_code == 404
