import math
import base64
from hashlib import sha256
from io import BytesIO

import pytest
from PIL import Image

from web.explainer import explainer
from web.explainer.app import FIXED_CHECKPOINT, FIXED_PHOTO, create_app
from web.explainer.explainer import Node, Trace, make_trace
from web.explainer.recognition import ExpressionRecognizer

import torch
from torch import nn
from torch.nn import functional as F


@pytest.fixture(scope="module")
def run():
    if not FIXED_CHECKPOINT.is_file():
        pytest.fail(f"Install demo_weights.zip first: {FIXED_CHECKPOINT}")
    torch.set_num_threads(2)
    recognizer = ExpressionRecognizer(FIXED_CHECKPOINT, "cuda:0")
    client = create_app(recognizer).test_client()
    response = client.get("/api/explore")
    assert response.status_code == 200
    assert next(recognizer.baseline.parameters()).is_cuda
    result = response.get_json()
    with Image.open(BytesIO(base64.b64decode(result["preview"]))) as image:
        photo = image.convert("RGB")
    return client, result, recognizer, photo


def read(run, node_id, **query):
    client, _, _, _ = run
    response = client.get(f"/api/explore/{node_id}", query_string=query)
    assert response.status_code == 200, response.get_json()
    return response.get_json()


def test_overview_has_all_blocks_and_matches_the_repository_model(run):
    _, result, recognizer, photo = run
    layers = {node["id"]: node for node in result["nodes"]}
    assert layers["input"]["shape"] == [3, 224, 224]
    assert layers["conv1"]["shape"] == [64, 112, 112]
    assert len(layers["conv1"]["tiles"]) == 8
    assert layers["conv1"]["tiles"][0]["width"] == 56
    assert layers["maxpool"]["shape"] == [64, 56, 56]
    for stage, channels, side in ((1, 64, 56), (2, 128, 28), (3, 256, 14), (4, 512, 7)):
        for block in (0, 1):
            assert layers[f"layer{stage}.{block}.relu2"]["shape"] == [channels, side, side]
    assert layers["layer2.0.add"]["parents"] == ["layer2.0.bn2", "layer2.0.downsample.1"]
    assert layers["gap"]["shape"] == [512]
    with torch.inference_mode():
        batch = recognizer.baseline_transform(recognizer.resize(photo)).unsqueeze(0).to(recognizer.device)
        expected = recognizer.baseline(batch).softmax(dim=1)[0].tolist()
    assert [row["value"] for row in result["scores"]] == pytest.approx(expected, abs=1e-7)


def test_conv_at_border_reconstructs_full_value_and_selected_partial(run):
    conv = read(run, "conv1", channel=1, y=0, x=0, source_channel=2)
    assert conv["window"] == {"y": -3, "x": -3, "height": 7, "width": 7}
    assert conv["patch"][0] == [0] * 7
    assert len(conv["connections"]) == 3
    assert (conv["partial"]["width"], conv["partial"]["height"]) == (112, 112)
    partial = sum(sample * weight for row, weights in zip(conv["patch"], conv["kernel"], strict=True)
                  for sample, weight in zip(row, weights, strict=True))
    assert conv["connections"][2]["contribution"] == pytest.approx(partial, abs=1e-7)
    bias = next(term["value"] for term in conv["terms"] if term["label"] == "bias")
    assert sum(term["contribution"] for term in conv["connections"]) + bias == pytest.approx(
        conv["value"], abs=2e-5)


def test_relu_pool_projection_and_classifier_can_be_recalculated(run):
    bn = read(run, "bn1", channel=31, y=4, x=5)
    terms = {term["label"]: term["value"] for term in bn["terms"]}
    normalized = (terms["input"] - terms["running mean"]) / math.sqrt(terms["running variance"] + terms["epsilon"])
    assert terms["gamma"] * normalized + terms["beta"] == pytest.approx(bn["value"], abs=1e-6)
    relu = read(run, "relu", channel=31, y=4, x=5)
    assert relu["patch"][0][0] == bn["value"]
    assert relu["value"] == max(0, bn["value"])

    pool = read(run, "maxpool", channel=31, y=0, x=0)
    assert pool["patch"][0] == [None] * 3
    assert pool["value"] == max(value for row in pool["patch"] for value in row if value is not None)

    add = read(run, "layer2.0.add", channel=23, y=11, x=13)
    main = read(run, "layer2.0.bn2", channel=23, y=11, x=13)
    shortcut = read(run, "layer2.0.downsample.1", channel=23, y=11, x=13)
    assert add["value"] == pytest.approx(main["value"] + shortcut["value"], abs=1e-6)

    gap = read(run, "gap", channel=123)
    assert sum(map(sum, gap["patch"])) / 49 == pytest.approx(gap["value"], abs=2e-6)
    _, _, recognizer, photo = run
    with torch.inference_mode():
        batch = recognizer.baseline_transform(photo).unsqueeze(0).to(recognizer.device)
        features = recognizer.baseline.features(batch)
        expected_vector = recognizer.baseline.gap(features).flatten().tolist()
    assert len(gap["vector"]) == 512
    assert gap["vector"] == pytest.approx(expected_vector, abs=2e-6)
    assert gap["vector"][123] == gap["value"]
    linear = read(run, "fc", channel=4, source_channel=123)
    assert linear["patch"][0][0] == gap["value"]
    bias = next(term["value"] for term in linear["terms"] if term["label"] == "bias")
    assert sum(term["contribution"] for term in linear["connections"]) + bias == pytest.approx(
        linear["value"], abs=2e-6)
    logits = [read(run, "fc", channel=channel)["value"] for channel in range(7)]
    top = max(logits)
    expected = math.exp(logits[4] - top) / sum(math.exp(value - top) for value in logits)
    assert read(run, "softmax", channel=4)["value"] == pytest.approx(expected, abs=5e-7)


def test_example_pixels_checkpoint_and_normalization_are_fixed(run):
    client, original, _, photo = run
    assert photo.size == (224, 224)
    with Image.open(FIXED_PHOTO) as portrait:
        assert sha256(portrait.tobytes()).hexdigest() == "2d9123e1da417157fa3d14306fda84fd791bde119c9beae2b4bb31c2c9d076c8"
        width, height = portrait.size
        expected_crop = portrait.crop((62, 42, 167, 147)).resize((224, 224), Image.Resampling.BILINEAR)
    assert photo.tobytes() == expected_crop.tobytes()
    assert original["source_photo"] == {"crop": [62, 42, 167, 147], "width": width, "height": height}
    assert original["checkpoint"] == FIXED_CHECKPOINT.name
    assert max(original["scores"], key=lambda row: row["value"])["label"] == "happiness"
    assert client.get("/api/explore").get_json() == original
    y, x = 41, 32
    for channel, (mean, std) in enumerate(zip((.485, .456, .406), (.229, .224, .225), strict=True)):
        detail = read(run, "normalize", channel=channel, y=y, x=x)
        assert detail["input"]["palette"] == "gray"
        expected = (photo.getpixel((x, y))[channel] / 255 - mean) / std
        assert detail["value"] == pytest.approx(expected, abs=1e-6)
    assert client.get("/api/explore/unknown").status_code == 404
    assert client.get("/api/explore/conv1?channel=64").status_code == 400


def test_first_convolution_uses_three_distinct_kernel_slices_with_one_scale(run):
    detail = read(run, "conv1", channel=0, y=56, x=56)
    branches = detail["branches"]
    kernels = [tuple(value for row in branch["kernel"] for value in row) for branch in branches]
    assert len(set(kernels)) == 3
    for branch in branches:
        assert (branch["input"]["width"], branch["input"]["height"]) == (224, 224)
        assert (branch["output"]["width"], branch["output"]["height"]) == (112, 112)
    limit = max(abs(value) for kernel in kernels for value in kernel)
    assert detail["kernel_scale"] == [-limit, limit]


def test_first_convolution_scan_steps_and_wraps_by_model_stride(run):
    for (y, x), (input_y, input_x) in [
        ((0, 0), (-3, -3)),
        ((0, 1), (-3, -1)),
        ((0, 111), (-3, 219)),
        ((1, 0), (-1, -3)),
    ]:
        detail = read(run, "conv1", y=y, x=x)
        assert detail["stride"] == [2, 2]
        assert detail["padding"] == [3, 3]
        assert detail["window"] == {"y": input_y, "x": input_x, "height": 7, "width": 7}
        assert detail["output_point"] == {"y": y, "x": x}


def test_convolution_keeps_source_rows_stable_when_the_window_moves(run):
    first = read(run, "layer1.0.conv1", channel=5, source_channel=17, y=0, x=0)
    second = read(run, "layer1.0.conv1", channel=5, source_channel=17, y=20, x=23)
    expected = list(range(16, 24))
    assert [branch["channel"] for branch in first["branches"]] == expected
    assert [branch["channel"] for branch in second["branches"]] == expected
    assert first["branches"][1]["output"]["pixels"] == second["branches"][1]["output"]["pixels"]
    assert len(second["connections"]) == 64
    assert sum(branch["contribution"] for branch in second["connections"]) == pytest.approx(second["value"], abs=2e-5)


@pytest.mark.parametrize(("node", "query"), [
    ("conv1", {"y": -1}), ("conv1", {"x": 112}), ("conv1", {"x": "3.5"}),
    ("conv1", {"source_channel": 3}), ("bn1", {"source_channel": 99999}),
    ("relu", {"channel": 4, "source_channel": 3}), ("gap", {"y": 1}),
    ("softmax", {"x": 5}), ("fc", {"maps": "false"}),
])
def test_detail_rejects_invalid_coordinates_sources_and_map_options(run, node, query):
    response = run[0].get(f"/api/explore/{node}", query_string=query)
    assert response.status_code == 400
    assert response.get_json()["error"]


def test_detail_reports_actual_border_padding_for_stride_two(run):
    for node, first, last, last_y in (("conv1", 3, 2, 111), ("maxpool", 1, 0, 55),
                                      ("layer2.0.conv1", 1, 0, 27)):
        assert read(run, node)["effective_padding"] == {"top": first, "bottom": 0, "left": first, "right": 0}
        assert read(run, node, y=last_y, x=last_y)["effective_padding"] == {
            "top": 0, "bottom": last, "left": 0, "right": last,
        }


def test_maxpool_reports_all_equal_maxima_without_counting_padding():
    relu = Node("relu", "ReLU", "relu", "stem", (), torch.zeros((1, 3, 3)))
    pool = Node("pool", "Pool", "maxpool", "stem", ("relu",), torch.zeros((1, 2, 2)),
                nn.MaxPool2d(3, stride=2, padding=1))
    detail = Trace("dummy", {"relu": relu, "pool": pool}).detail("pool")
    assert detail["winner"] == {"y": 0, "x": 0}
    assert detail["winners"] == [{"y": y, "x": x} for y in range(2) for x in range(2)]
    assert detail["tie_count"] == 4


def test_overview_downsampling_preserves_signed_peaks_and_matches_its_scale():
    checker = torch.ones((112, 112))
    checker[::2, 1::2] = -3
    checker[1::2, ::2] = -3
    node = Node("test", "Synthetic", "conv", "stem", (), checker[None])
    tile = node.overview()["tiles"][0]
    assert (tile["width"], tile["height"]) == (56, 56)
    assert tile["range"] == [-3, -3]
    assert tile["scale"] == [-3, 3]
    assert set(base64.b64decode(tile["pixels"])) == {0}


def test_spatial_detail_keeps_native_resolution_for_larger_inputs():
    values = torch.ones((1, 80, 100))
    source = Node("source", "Source", "relu", "stem", (), values)
    conv = nn.Conv2d(1, 1, 1, bias=False)
    result = Node("conv", "Convolution", "conv", "stem", ("source",), conv(values[None])[0].detach(), conv)
    detail = Trace("dummy", {"source": source, "conv": result}).detail("conv", y=79, x=99)
    for tile in (detail["input"], detail["output"], detail["partial"], detail["branches"][0]["output"]):
        assert (tile["height"], tile["width"]) == (80, 100)
    assert detail["output_point"] == {"y": 79, "x": 99}


def test_convolution_reuses_partial_maps_and_has_consistent_lightweight_results(run, monkeypatch):
    conv2d = F.conv2d
    calls = []
    encoded_tiles = []
    tile = explainer._tile

    def count_partials(*args, **kwargs):
        calls.append(kwargs["groups"])
        return conv2d(*args, **kwargs)

    def count_tiles(*args, **kwargs):
        encoded_tiles.append(1)
        return tile(*args, **kwargs)

    monkeypatch.setattr(F, "conv2d", count_partials)
    monkeypatch.setattr(explainer, "_tile", count_tiles)
    light = read(run, "layer1.0.conv1", channel=53, source_channel=17, y=3, x=4, maps=0)
    assert calls == encoded_tiles == []
    full = read(run, "layer1.0.conv1", channel=53, source_channel=17, y=3, x=4)
    for key in ("input", "output", "partial", "partial_scale"):
        assert key not in light
        full.pop(key)
    for branch in full["branches"]:
        del branch["input"], branch["output"]
    assert light == full
    assert len(calls) == 1

    cold_encodes = len(encoded_tiles)
    assert cold_encodes > 0
    first = read(run, "layer1.0.conv1", channel=53, source_channel=17, y=4, x=4)
    assert len(encoded_tiles) == cold_encodes
    second = read(run, "layer1.0.conv1", channel=53, source_channel=57, y=4, x=5)
    assert len(calls) == 1
    assert first["partial_scale"] == second["partial_scale"]
    assert first["partial"]["scale"] == second["partial"]["scale"] == first["partial_scale"]
    assert " + 0 =" not in first["formula"]


def test_normalization_formula_uses_supplied_transform(run):
    _, _, recognizer, photo = run
    rgb = recognizer.to_tensor(photo)
    mean, std = (.2, .3, .4), (.5, .6, .7)
    batch = ((rgb - rgb.new_tensor(mean)[:, None, None]) / rgb.new_tensor(std)[:, None, None])[None].to(recognizer.device)
    trace = make_trace(recognizer.baseline, batch, rgb, "synthetic", mean=mean, std=std)
    detail = trace.detail("normalize", channel=1, y=32, x=41)
    terms = {term["label"]: term["value"] for term in detail["terms"]}
    assert terms["mean"] == .3
    assert terms["standard deviation"] == .6
    assert (terms["input"] - terms["mean"]) / terms["standard deviation"] == pytest.approx(detail["value"], abs=1e-7)
    with pytest.raises(ValueError, match="does not reproduce"):
        make_trace(recognizer.baseline, batch, rgb, "synthetic", mean=std, std=mean)


def test_block_trace_supports_separate_registered_relus_and_rejects_incompatible_forward(run, monkeypatch):
    _, _, recognizer, photo = run
    rgb = recognizer.to_tensor(photo)
    batch = recognizer.baseline_transform(photo).unsqueeze(0).to(recognizer.device)
    target = recognizer.baseline.features[4][0]
    monkeypatch.setattr(target, "first_relu", nn.ReLU(inplace=True), raising=False)
    monkeypatch.setattr(target, "second_relu", nn.ReLU(inplace=True), raising=False)

    def forward(x):
        main = target.first_relu(target.bn1(target.conv1(x)))
        main = target.bn2(target.conv2(main))
        return target.second_relu(main + x)

    monkeypatch.setattr(target, "forward", forward)
    trace = make_trace(recognizer.baseline, batch, rgb, "synthetic")
    assert torch.equal(trace.nodes["layer1.0.add"].values,
                       trace.nodes["layer1.0.bn2"].values + trace.nodes["maxpool"].values)
    assert torch.equal(trace.nodes["layer1.0.relu2"].values, trace.nodes["layer1.0.add"].values.relu())

    def no_registered_relu(x):
        return F.relu(target.bn2(target.conv2(F.relu(target.bn1(target.conv1(x))))) + x)

    monkeypatch.setattr(target, "forward", no_registered_relu)
    with pytest.raises(RuntimeError, match="layer1[.]0"):
        make_trace(recognizer.baseline, batch, rgb, "synthetic")

    def wrong_shortcut(x):
        main = target.first_relu(target.bn1(target.conv1(x)))
        main = target.bn2(target.conv2(main))
        return target.second_relu(main)

    monkeypatch.setattr(target, "forward", wrong_shortcut)
    with pytest.raises(RuntimeError, match="second ReLU input"):
        make_trace(recognizer.baseline, batch, rgb, "synthetic")
