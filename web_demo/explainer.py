"""Expose the operations and selected scalar calculations in a ResNet18 forward pass."""

import base64
import math
from contextlib import ExitStack
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

# Import recognition first to preserve its Windows NumPy/SciPy initialization order.
from .recognition import LABELS, score_rows

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.modules.utils import _pair


def _bounds(values):
    return [part.item() for part in values.aminmax()]


def _activation_scale(*bounds):
    low = min(pair[0] for pair in bounds)
    high = max(pair[1] for pair in bounds)
    if low < 0:
        limit = max(-low, high)
        return [-limit, limit]
    return [0., high]


def _thumbnail(values, limit, *, average=False):
    if max(values.shape) <= limit:
        return values
    shape = tuple(min(size, limit) for size in values.shape)
    if average:
        return F.adaptive_avg_pool2d(values[None], shape)[0]
    maximum = F.adaptive_max_pool2d(values[None], shape)[0]
    minimum = -F.adaptive_max_pool2d(-values[None], shape)[0]
    return torch.where(minimum.abs() > maximum.abs(), minimum, maximum)


def _tile(values, scale, palette=None):
    bounds = _bounds(values)
    low, high = scale
    intensity = (values - low) / (high - low) if high > low else torch.zeros_like(values)
    pixels = intensity.mul(255).clamp(0, 255).round().byte().contiguous().numpy().tobytes()
    tile = {"width": values.shape[1], "height": values.shape[0],
            "pixels": base64.b64encode(pixels).decode("ascii"), "range": bounds, "scale": list(scale)}
    if palette is not None:
        tile["palette"] = palette
    return tile


def _plane(values, channel):
    # Pack the classifier input into 32 columns; class outputs form a single row.
    if values.ndim == 1:
        return values.reshape(-1, 32 if values.numel() == 512 else values.numel())
    return values[channel]


def _window(y, x, height=1, width=1):
    return {"y": y, "x": x, "height": height, "width": width}


def _sample_window(values, window, kernel, dilation, fill):
    y, x = window["y"], window["x"]
    rows = y + torch.arange(kernel[0]) * dilation[0]
    cols = x + torch.arange(kernel[1]) * dilation[1]
    valid = ((rows >= 0) & (rows < values.shape[-2]))[:, None] & (
        (cols >= 0) & (cols < values.shape[-1]))[None, :]
    patch = values[..., rows.clamp(0, values.shape[-2] - 1)[:, None],
                   cols.clamp(0, values.shape[-1] - 1)[None, :]]
    return patch.masked_fill(~valid, fill)


def _receptive_field(module, y, x, input_shape):
    kernel = _pair(module.kernel_size)
    stride = _pair(module.stride)
    padding = _pair(module.padding)
    dilation = _pair(module.dilation)
    span = [(size - 1) * step + 1 for size, step in zip(kernel, dilation, strict=True)]
    window = _window(y * stride[0] - padding[0], x * stride[1] - padding[1], *span)

    def padded_taps(start, size, step, extent):
        first = min(size, max(0, (-start + step - 1) // step))
        last = min(size, max(0, (start + (size - 1) * step - extent) // step + 1))
        return first, last

    top, bottom = padded_taps(window["y"], kernel[0], dilation[0], input_shape[-2])
    left, right = padded_taps(window["x"], kernel[1], dilation[1], input_shape[-1])
    return kernel, dilation, {"window": window, "stride": list(stride),
                              "padding": list(padding), "dilation": list(dilation),
                              "effective_padding": dict(top=top, bottom=bottom, left=left, right=right)}


def _terms(**values):
    return [{"label": label.replace("_", " "), "value": value} for label, value in values.items()]


def _index(index, count, label):
    if not 0 <= index < count:
        raise ValueError(f"{label} must be between 0 and {count - 1}")
    return index


def _sum_formula(operands, total, bias, value):
    reconstruction = f"{total + (bias or 0.):.9g}"
    observed = f"{value:.9g}"
    formula = f"Σ {operands}"
    if bias is not None:
        sign = "−" if bias < 0 else "+"
        formula += f" {sign} {abs(bias):.9g}"
    formula += f" = {reconstruction}"
    if reconstruction != observed:
        formula += f" ≈ {observed}"
    return formula


@dataclass
class Node:
    id: str
    name: str
    kind: str
    stage: str
    parents: tuple
    values: torch.Tensor
    module: nn.Module | None = None

    def __post_init__(self):
        self.range = _bounds(self.values)
        self.scale = [0., 1.] if self.kind in {"input", "softmax"} else _activation_scale(self.range)
        self.palette = "gray" if self.kind == "input" else None

    def map(self, channel, scale=None):
        return _tile(_plane(self.values, channel), self.scale if scale is None else scale, self.palette)

    def overview(self):
        count = self.values.shape[0]
        channels = range(count) if count <= 8 else (0, 1, 2, 3, count // 4, count // 2, 3 * count // 4, count - 1)
        if self.values.ndim == 1:
            tiles = [{"channel": channel, "value": self.values[channel].item()} for channel in channels]
        else:
            previews = [_thumbnail(self.values[channel], 56, average=self.kind == "input")
                        for channel in channels]
            scale = self.scale if self.kind == "input" else _activation_scale(*map(_bounds, previews))
            tiles = [{"channel": channel, **_tile(preview, scale, self.palette)}
                     for channel, preview in zip(channels, previews, strict=True)]
        return {"id": self.id, "name": self.name, "kind": self.kind, "stage": self.stage,
                "parents": list(self.parents), "shape": list(self.values.shape), "range": self.range,
                "tiles": tiles}


class Trace:
    def __init__(self, checkpoint, nodes, normalization=None):
        self.checkpoint = Path(checkpoint).name
        self.nodes = nodes
        self.normalization = normalization
        self._map = lru_cache(maxsize=128)(self._make_map)
        self._weights = lru_cache(maxsize=64)(self._conv_weights)
        self._partials = lru_cache(maxsize=16)(self._conv_partials)
        self._partial_map = lru_cache(maxsize=128)(self._make_partial_map)

    def overview(self):
        return {"checkpoint": self.checkpoint, "nodes": [node.overview() for node in self.nodes.values()],
                "scores": score_rows(self.nodes["softmax"].values.tolist())}

    @torch.inference_mode()
    def detail(self, node_id, channel=0, y=0, x=0, source_channel=None, *, include_maps=True):
        node = self.nodes[node_id]
        channel = _index(channel, node.values.shape[0], "Channel")
        plane = _plane(node.values, channel)
        if node.values.ndim == 1:
            _index(y, 1, "Row")
            _index(x, 1, "Column")
            value = node.values[channel].item()
            output_point = {"y": channel // plane.shape[1], "x": channel % plane.shape[1]}
        else:
            y = _index(y, plane.shape[0], "Row")
            x = _index(x, plane.shape[1], "Column")
            value = plane[y, x].item()
            output_point = {"y": y, "x": x}

        result = {"node": node.id, "channel": channel, "y": y, "x": x, "source_channel": channel,
                  "source_count": node.values.shape[0], "output_point": output_point, "value": value,
                  "window": _window(y, x), "kernel": [], "patch": [], "terms": [], "branches": [],
                  "connections": []}
        selectable_sources = {"conv", "fc", "softmax", "channel_sum"}
        if node.kind not in selectable_sources and source_channel not in (None, channel):
            raise ValueError("The source channel must equal the output channel for this operation")
        if node.kind == "input":
            if include_maps:
                tile = self._map(node.id, channel, None)
                result.update(input=tile, output=tile)
            result.update(formula=f"RGB[{channel}, {y}, {x}] = {value:.9g}", patch=[[value]])
            return result

        parent = self.nodes[node.parents[0]]
        if node.kind in selectable_sources:
            source_count = parent.values.shape[0]
            selected = channel if node.kind == "softmax" else 0
            source_channel = selected if source_channel is None else source_channel
            result.update(source_channel=_index(source_channel, source_count, "Source channel"),
                          source_count=source_count)
        scale = None
        if node.kind in {"relu", "maxpool", "add"}:
            scale = tuple(_activation_scale(node.range, *(self.nodes[key].range for key in node.parents)))
        if include_maps:
            result["input"] = self._map(parent.id, result["source_channel"], scale)
            result["output"] = self._map(node.id, channel, scale)
        if node.kind == "conv":
            self._conv(node, parent, result, include_maps)
        elif node.kind == "add":
            self._add(node, parent, result, scale, include_maps)
        else:
            operations = {"maxpool": self._maxpool, "fc": self._fc,
                          "softmax": self._softmax, "gap": self._gap}
            if node.kind in operations:
                operations[node.kind](node, parent, result)
            else:
                self._pointwise(node, parent, result, include_maps)
        return result

    def _make_map(self, node_id, channel, scale):
        return self.nodes[node_id].map(channel, scale)

    def _pointwise(self, node, parent, result, include_maps):
        channel, y, x, value = (result[key] for key in ("channel", "y", "x", "value"))
        source = (parent.values[channel] if parent.values.ndim == 1 else parent.values[channel, y, x]).item()
        if node.kind == "normalize":
            if self.normalization is None:
                formula = "Normalization parameters were not supplied"
                terms = _terms(input=source)
            else:
                means, stds = self.normalization
                mean, std = means[channel], stds[channel]
                formula = f"({source:.9g} − ({mean:.9g})) ÷ {std:.9g} = {value:.9g}"
                terms = _terms(input=source, mean=mean, standard_deviation=std)
        elif node.kind == "bn":
            module = node.module
            mean, variance, gamma, beta = (tensor[channel].item() for tensor in (
                module.running_mean, module.running_var, module.weight, module.bias))
            sign = "−" if beta < 0 else "+"
            formula = (f"{gamma:.9g} × ({source:.9g} − ({mean:.9g})) ÷ "
                       f"√({variance:.9g} + {module.eps:.9g}) {sign} {abs(beta):.9g} = {value:.9g}")
            terms = _terms(input=source, running_mean=mean, running_variance=variance,
                           gamma=gamma, beta=beta, epsilon=module.eps)
        else:
            formula = f"max(0, {source:.9g}) = {value:.9g}"
            terms = _terms(input=source)
        result.update(formula=formula, patch=[[source]], terms=terms)

    def _conv_weights(self, node_id, channel):
        module = self.nodes[node_id].module
        weights = module.weight[channel].detach().cpu()
        limit = weights.abs().max().item()
        return weights, [-limit, limit]

    def _conv_partials(self, node_id, channel):
        node = self.nodes[node_id]
        module = node.module
        values = self.nodes[node.parents[0]].values
        weights, _ = self._weights(node_id, channel)
        partials = F.conv2d(values[None], weights[:, None], stride=module.stride,
                            padding=module.padding, dilation=module.dilation, groups=len(weights))[0]
        return partials, _activation_scale(_bounds(partials))

    def _make_partial_map(self, node_id, channel, source):
        partials, scale = self._partials(node_id, channel)
        return _tile(partials[source], scale)

    def _conv(self, node, parent, result, include_maps):
        channel, y, x, source, value = (result[key] for key in ("channel", "y", "x", "source_channel", "value"))
        module = node.module
        kernel, dilation, geometry = _receptive_field(module, y, x, parent.values.shape)
        patches = _sample_window(parent.values, geometry["window"], kernel, dilation, 0.)
        weights, kernel_scale = self._weights(node.id, channel)
        products = patches.double() * weights.double()
        contributions = products.sum(dim=(1, 2)).tolist()
        bias = module.bias[channel].item() if module.bias is not None else None
        total = sum(contributions)
        connections = [{"channel": index, "contribution": contribution}
                       for index, contribution in enumerate(contributions)]
        start = (source // 8) * 8
        branches = []
        for index in range(start, min(start + 8, len(connections))):
            branch = {**connections[index], "node": parent.id, "label": f"Channel {index}",
                      "kernel": weights[index].tolist()}
            if include_maps:
                branch.update(input=self._map(parent.id, index, None),
                              output=self._partial_map(node.id, channel, index))
            branches.append(branch)
        if include_maps:
            _, partial_scale = self._partials(node.id, channel)
            result.update(partial=self._partial_map(node.id, channel, source), partial_scale=partial_scale)
        bias_value = bias or 0.
        result.update(**geometry, has_bias=bias is not None, kernel_scale=kernel_scale,
                      kernel=weights[source].tolist(), patch=patches[source].tolist(),
                      products=products[source].tolist(), connections=connections, branches=branches,
                      formula=_sum_formula("input × kernel", total, bias, value),
                      terms=_terms(selected_contribution=contributions[source], other_channels=total - contributions[source],
                                   bias=bias_value, reconstructed=total + bias_value))

    @staticmethod
    def _maxpool(node, parent, result):
        channel, y, x, value = (result[key] for key in ("channel", "y", "x", "value"))
        kernel, dilation, geometry = _receptive_field(node.module, y, x, parent.values.shape)
        window = geometry["window"]
        patch = _sample_window(parent.values[channel], window, kernel, dilation, float("-inf"))
        winners = [{"y": window["y"] + row * dilation[0], "x": window["x"] + column * dilation[1]}
                   for row, column in patch.eq(value).logical_and(patch.isfinite()).nonzero().tolist()]
        candidates = [[number if math.isfinite(number) else None for number in row] for row in patch.tolist()]
        arguments = ", ".join(f"{number:.9g}" if number is not None else "−∞"
                              for row in candidates for number in row)
        result.update(**geometry, patch=candidates, winner=winners[0] if winners else None, winners=winners,
                      tie_count=len(winners), formula=f"max({arguments}) = {value:.9g}", terms=_terms(maximum=value))

    def _add(self, node, parent, result, scale, include_maps):
        channel, y, x, value = (result[key] for key in ("channel", "y", "x", "value"))
        shortcut = self.nodes[node.parents[1]]
        main_value = parent.values[channel, y, x].item()
        shortcut_value = shortcut.values[channel, y, x].item()
        branches = []
        for label, operand, contribution in (("Main branch", parent, main_value),
                                             ("Shortcut", shortcut, shortcut_value)):
            branch = {"label": label, "node": operand.id, "channel": channel, "contribution": contribution}
            if include_maps:
                tile = self._map(operand.id, channel, scale)
                branch.update(input=tile, output=tile)
            branches.append(branch)
        result.update(patch=[[main_value]], branches=branches,
                      formula=f"({main_value:.9g}) + ({shortcut_value:.9g}) = {value:.9g}",
                      terms=_terms(main_branch=main_value, shortcut=shortcut_value))

    @staticmethod
    def _gap(node, parent, result):
        plane = parent.values[result["channel"]]
        total = plane.double().sum().item()
        count = plane.numel()
        value = result["value"]
        result.update(window=_window(0, 0, *plane.shape), patch=plane.tolist(), vector=node.values.tolist(),
                      formula=f"{total:.9g} ÷ {count} ≈ {value:.9g}",
                      terms=_terms(sum=total, sample_count=count, reconstructed=total / count))

    @staticmethod
    def _fc(node, parent, result):
        channel, source, value = (result[key] for key in ("channel", "source_channel", "value"))
        values = parent.values.flatten().double()
        weights = node.module.weight[channel].detach().cpu().double()
        bias = node.module.bias[channel].item() if node.module.bias is not None else None
        products = values * weights
        contribution = products[source].item()
        total = products.sum().item()
        source_y, source_x = divmod(source, _plane(parent.values, source).shape[1])
        source_value = values[source].item()
        weight = weights[source].item()
        connections = [{"channel": index, "contribution": item}
                       for index, item in enumerate(products.tolist())]
        bias_value = bias or 0.
        result.update(window=_window(source_y, source_x), patch=[[source_value]], kernel=[[weight]], has_bias=bias is not None,
                      products=[[contribution]], connections=connections,
                      terms=_terms(input=source_value, weight=weight, selected_contribution=contribution,
                                   remaining_contributions=total - contribution, bias=bias_value, reconstructed=total + bias_value),
                      formula=_sum_formula("feature × weight", total, bias, value))

    @staticmethod
    def _softmax(node, parent, result):
        channel, source, value = (result[key] for key in ("channel", "source_channel", "value"))
        logits = parent.values.double()
        shift = logits.max().item()
        exponentials = (logits - shift).exp()
        denominator = exponentials.sum().item()
        numerator = exponentials[channel].item()
        connections = [{"channel": index, "label": label, "contribution": item}
                       for index, (label, item) in enumerate(zip(LABELS, exponentials.tolist(), strict=True))]
        result.update(window=_window(0, source), patch=[logits.tolist()], connections=connections,
                      formula=f"exp({logits[channel].item():.9g} − ({shift:.9g})) ÷ {denominator:.9g} ≈ {value:.9g}",
                      terms=_terms(selected_logit=logits[channel].item(), shift=shift,
                                   numerator=numerator, denominator=denominator,
                                   source_logit=logits[source].item(), source_exponential=exponentials[source].item()))


def make_trace(model, batch, rgb, checkpoint, *, mean=None, std=None):
    """Capture one inference from the repository's ResNet18 in evaluation mode."""
    return _capture_trace(model, batch, rgb, checkpoint, mean=mean, std=std)


@torch.inference_mode()
def _capture_trace(model, batch, rgb, checkpoint, *, mean, std, capture_tail=None, trace_type=Trace):
    if model.training or batch.ndim != 4 or batch.shape[:2] != (1, 3) or rgb.shape != batch.shape[1:]:
        raise ValueError("The explainer requires an evaluation model and one aligned CHW RGB image")
    normalization = None
    if mean is not None or std is not None:
        if mean is None or std is None:
            raise ValueError("Normalization requires both mean and standard deviation")
        means, stds = tuple(map(float, mean)), tuple(map(float, std))
        if (len(means) != 3 or len(stds) != 3 or not all(map(math.isfinite, (*means, *stds)))
                or any(value <= 0 for value in stds)):
            raise ValueError("Normalization requires three finite means and positive standard deviations")
        expected = (rgb.to(batch) - batch.new_tensor(means)[:, None, None]) / batch.new_tensor(stds)[:, None, None]
        if not torch.allclose(expected, batch[0], rtol=1e-6, atol=1e-7):
            raise ValueError("The supplied normalization does not reproduce the input batch")
        normalization = means, stds

    nodes = {}

    def add(key, name, kind, stage, parents, tensor, module=None):
        # BatchNorm outputs and the residual sum are subsequently mutated by torchvision's in-place ops.
        if key in nodes:
            raise RuntimeError(f"Operator {key} ran more than once in one trace")
        values = tensor.detach().to(device="cpu", copy=True)
        nodes[key] = Node(key, name, kind, stage, parents, values, module)

    add("input", "RGB", "input", "stem", (), rgb)
    add("normalize", "Normalize", "normalize", "stem", ("input",), batch[0])

    with ExitStack() as hooks:
        def watch(module, key, name, kind, stage, *parents):
            def save(_module, _args, output):
                values = output[0].flatten() if kind == "gap" else output[0]
                add(key, name, kind, stage, parents, values, module)

            hooks.callback(module.register_forward_hook(save).remove)

        def watch_block(block, stage, index, previous):
            prefix = f"{stage}.{index}."
            watch(block.conv1, prefix + "conv1", "Conv 1", "conv", stage, previous)
            watch(block.bn1, prefix + "bn1", "BN 1", "bn", stage, prefix + "conv1")
            watch(block.conv2, prefix + "conv2", "Conv 2", "conv", stage, prefix + "relu1")
            watch(block.bn2, prefix + "bn2", "BN 2", "bn", stage, prefix + "conv2")
            shortcut = previous
            if block.downsample is not None:
                watch(block.downsample[0], prefix + "downsample.0", "Shortcut Conv", "conv", stage, previous)
                shortcut = prefix + "downsample.1"
                watch(block.downsample[1], shortcut, "Shortcut BN", "bn", stage, prefix + "downsample.0")

            relu_calls = 0

            def require(condition, detail):
                if not condition:
                    raise RuntimeError(f"Unsupported BasicBlock {stage}.{index}: {detail}")

            def before_relu(_module, args):
                nonlocal relu_calls
                relu_calls += 1
                if relu_calls == 1:
                    require(prefix + "bn1" in nodes and prefix + "bn2" not in nodes,
                            "the first ReLU must follow BN 1")
                elif relu_calls == 2:
                    require(prefix + "bn2" in nodes and shortcut in nodes,
                            "the second ReLU must follow both residual branches")
                    # Snapshot the actual sum before an in-place activation can mutate it.
                    add(prefix + "add", "Add", "add", stage, (prefix + "bn2", shortcut), args[0][0])
                else:
                    require(False, "the block must execute exactly two ReLU operations")

            def after_relu(module, _args, output):
                key, name, parent = ("relu2", "ReLU 2", "add") if relu_calls == 2 else (
                    "relu1", "ReLU 1", "bn1")
                add(prefix + key, name, "relu", stage, (prefix + parent,), output[0], module)

            def check(_module, _args, output):
                require(relu_calls == 2 and prefix + "relu2" in nodes, "expected two registered ReLU calls")
                first = nodes[prefix + "relu1"].values
                summed = nodes[prefix + "add"].values
                last = nodes[prefix + "relu2"].values
                expected = nodes[prefix + "bn2"].values + nodes[shortcut].values
                require(torch.allclose(summed, expected, rtol=1e-6, atol=1e-7),
                        "the second ReLU input must equal BN 2 + shortcut")
                require(torch.equal(first, nodes[prefix + "bn1"].values.relu())
                        and torch.equal(last, summed.relu()) and torch.equal(last, output[0].detach().cpu()),
                        "the ReLU outputs must match the recorded block flow")

            for module in block.modules():
                if isinstance(module, nn.ReLU):
                    hooks.callback(module.register_forward_pre_hook(before_relu).remove)
                    hooks.callback(module.register_forward_hook(after_relu).remove)
            hooks.callback(block.register_forward_hook(check).remove)
            return prefix + "relu2"

        conv, bn, relu, maxpool, *layers = model.features
        watch(conv, "conv1", "Conv 1", "conv", "stem", "normalize")
        watch(bn, "bn1", "BatchNorm", "bn", "stem", "conv1")
        watch(relu, "relu", "ReLU", "relu", "stem", "bn1")
        watch(maxpool, "maxpool", "MaxPool", "maxpool", "stem", "relu")
        previous = "maxpool"
        for level, layer in enumerate(layers, 1):
            for index, block in enumerate(layer):
                previous = watch_block(block, f"layer{level}", index, previous)
        if capture_tail is None:
            watch(model.gap, "gap", "GAP", "gap", "head", previous)
            watch(model.fc, "fc", "Linear", "fc", "head", "gap")
            logits, classifier_output = model(batch), "fc"
        else:
            logits, classifier_output = capture_tail(model, batch, previous, nodes, add, watch, hooks)

    add("softmax", "Softmax", "softmax", "head", (classifier_output,), logits.softmax(dim=1)[0])
    missing = {parent for node in nodes.values() for parent in node.parents if parent not in nodes}
    if missing:
        raise RuntimeError(f"Trace is missing operator inputs: {', '.join(sorted(missing))}")
    return trace_type(checkpoint, nodes, normalization)
