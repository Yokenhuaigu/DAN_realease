"""Check the DAN website against its trained model and operator equations."""

import math

import pytest
import torch
from PIL import Image

from web.explainer.app import DAN_CHECKPOINT, FIXED_CHECKPOINT, FIXED_FACE_BOX, FIXED_PHOTO, create_app
from web.explainer.recognition import ExpressionRecognizer


@pytest.fixture(scope="module")
def dan_run():
    if not DAN_CHECKPOINT.is_file():
        pytest.fail(f"Install demo_weights.zip first: {DAN_CHECKPOINT}")
    torch.set_num_threads(2)
    baseline = ExpressionRecognizer(FIXED_CHECKPOINT, "cuda:0")
    dan = ExpressionRecognizer(DAN_CHECKPOINT, "cuda:0", architecture="dan")
    client = create_app(baseline, dan).test_client()
    response = client.get("/api/dan/explore")
    assert response.status_code == 200, response.get_json()
    assert next(dan.baseline.parameters()).is_cuda
    return client, response.get_json(), dan


def get_detail(client, node, **query):
    response = client.get(f"/api/dan/explore/{node}", query_string=query)
    assert response.status_code == 200, response.get_json()
    return response.get_json()


def test_dan_page_is_independent_and_traces_the_trained_model(dan_run):
    client, overview, recognizer = dan_run
    dan_page = client.get("/dan").get_data(as_text=True)
    baseline_page = client.get("/").get_data(as_text=True)
    assert 'data-explore-api="/api/dan/explore"' in dan_page
    assert 'data-explore-api="/api/explore"' in baseline_page
    assert "注意力头" in dan_page and "多头融合" in dan_page
    assert 'data-stage="attention"' not in baseline_page
    assert 'type="file"' not in dan_page
    assert overview["checkpoint"] == DAN_CHECKPOINT.name
    assert overview["head_count"] == 4
    nodes = {node["id"]: node for node in overview["nodes"]}
    assert nodes["layer4.1.relu2"]["shape"] == [512, 7, 7]
    assert nodes["class_bn"]["parents"] == ["fc"]
    assert nodes["softmax"]["parents"] == ["class_bn"]

    with Image.open(FIXED_PHOTO) as source:
        face = recognizer.resize(source.convert("RGB").crop(FIXED_FACE_BOX))
    with torch.inference_mode():
        batch = recognizer.baseline_transform(face).unsqueeze(0).to(recognizer.device)
        logits, backbone, heads = recognizer.baseline(batch)
        raw_heads = torch.stack([getattr(recognizer.baseline, f"cat_head{i}")(backbone)[0]
                                 for i in range(4)])
    for index, record in enumerate(overview["fusion"]["heads"]):
        prefix = f"cat_head{index}."
        assert nodes[prefix + "spatial_weights"]["shape"] == [1, 7, 7]
        assert nodes[prefix + "spatial_scale"]["parents"] == ["layer4.1.relu2", prefix + "spatial_weights"]
        assert nodes[prefix + "channel_fc1"]["shape"] == [32]
        assert nodes[prefix + "channel_weights"]["shape"] == [512]
        assert record["values"] == pytest.approx(raw_heads[index].tolist(), abs=1e-6)
        assert record["log_values"] == pytest.approx(heads[0, index].tolist(), abs=1e-6)
    traced_logits = [tile["value"] for tile in nodes["class_bn"]["tiles"]]
    assert traced_logits == pytest.approx(logits[0].tolist(), abs=1e-6)
    assert [row["value"] for row in overview["scores"]] == pytest.approx(
        logits.softmax(dim=1)[0].tolist(), abs=1e-7)


def test_dan_explains_rectangular_convolution_and_four_head_fusion(dan_run):
    client, overview, _ = dan_run
    prefix = "cat_head2."
    for name, height, width in (("conv1x3", 1, 3), ("conv3x1", 3, 1)):
        sample = get_detail(client, prefix + name, channel=11, y=0, x=0, source_channel=3, maps=0)
        assert (sample["window"]["height"], sample["window"]["width"]) == (height, width)
        assert len(sample["connections"]) == 256
        partial = sum(value * weight for row, kernel in zip(sample["patch"], sample["kernel"], strict=True)
                      for value, weight in zip(row, kernel, strict=True))
        assert sample["connections"][3]["contribution"] == pytest.approx(partial, abs=1e-6)

    channel = 257
    raw = [head["values"][channel] for head in overview["fusion"]["heads"]]
    shift = max(raw)
    denominator = math.log(sum(math.exp(value - shift) for value in raw))
    expected = [value - shift - denominator for value in raw]
    for head_index, value in enumerate(expected):
        detail = get_detail(client, f"cat_head{head_index}.logsoftmax", channel=channel, maps=0)
        assert detail["value"] == pytest.approx(value, abs=2e-6)
    fused = get_detail(client, "fusion", channel=channel)
    assert len(fused["vector"]) == 512
    assert fused["vector"][channel] == fused["value"]
    # The CUDA reduction sums four float32 values. The reference uses Python floats.
    assert fused["value"] == pytest.approx(sum(expected), abs=1e-5)
    assert client.get("/api/dan/explore/fusion?channel=512").status_code == 400


def test_dan_reports_attention_and_final_batchnorm_calculations(dan_run):
    client, _, _ = dan_run
    prefix = "cat_head0."
    spatial = get_detail(client, prefix + "spatial_weights", y=2, x=5, source_channel=17)
    assert len(spatial["connections"]) == 512
    assert spatial["value"] == pytest.approx(math.fsum(
        term["contribution"] for term in spatial["connections"]), rel=1e-6, abs=1e-6)
    weighted = get_detail(client, prefix + "spatial_scale", channel=17, y=2, x=5)
    assert weighted["branches"][1]["channel"] == 0
    assert weighted["branches"][1]["contribution"] == spatial["value"]
    assert weighted["value"] == pytest.approx(
        math.prod(operand["contribution"] for operand in weighted["branches"]), rel=1e-6)

    gap = get_detail(client, prefix + "gap", channel=17)
    assert gap["value"] == pytest.approx(math.fsum(map(math.fsum, gap["patch"])) / 49, rel=1e-6)
    weights = get_detail(client, prefix + "channel_weights", channel=17)
    assert weights["value"] == pytest.approx(torch.tensor(weights["patch"][0][0]).sigmoid().item(), abs=1e-7)
    output = get_detail(client, prefix + "output", channel=17)
    assert output["value"] == pytest.approx(gap["value"] * weights["value"], rel=1e-6)

    fc = get_detail(client, "fc", channel=3, source_channel=17, maps=0)
    bias = next(term["value"] for term in fc["terms"] if term["label"] == "bias")
    assert fc["value"] == pytest.approx(math.fsum(
        term["contribution"] for term in fc["connections"]) + bias, rel=2e-6, abs=2e-6)
    bn = get_detail(client, "class_bn", channel=3)
    terms = {term["label"]: term["value"] for term in bn["terms"]}
    assert terms["input"] == fc["value"]
    normalized = (terms["input"] - terms["running mean"]) / math.sqrt(terms["running variance"] + terms["epsilon"])
    assert bn["value"] == pytest.approx(terms["gamma"] * normalized + terms["beta"], rel=1e-6, abs=1e-6)
    softmax = get_detail(client, "softmax", channel=3)
    assert softmax["patch"][0][3] == bn["value"]


def test_dan_fusion_maps_share_nonpositive_display_ranges(dan_run):
    client, overview, _ = dan_run
    fusion = overview["fusion"]
    fused_scale = [min(fusion["vector"]), 0.0]
    log_scale = [min(value for head in fusion["heads"] for value in head["log_values"]), 0.0]
    detail = get_detail(client, "fusion", channel=257)
    assert detail["output"]["scale"] == fused_scale
    for head, branch in zip(fusion["heads"], detail["branches"], strict=True):
        assert branch["input"]["scale"] == log_scale
        assert get_detail(client, head["log_id"], channel=257)["output"]["scale"] == log_scale
    assert get_detail(client, "fc", channel=3, source_channel=257)["input"]["scale"] == fused_scale
