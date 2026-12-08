"""Trace attention heads and fusion in the repository's DAN forward pass."""

from .explainer import Trace, _capture_trace, _plane, _sum_formula, _terms, _window

import torch


class DANTrace(Trace):
    def overview(self):
        fused = self.nodes["fusion"]
        heads = []
        for log_id in fused.parents:
            raw_id = log_id.removesuffix(".logsoftmax") + ".output" if log_id.endswith(".logsoftmax") else log_id
            heads.append({
                "id": raw_id,
                "log_id": log_id,
                "values": self.nodes[raw_id].values.tolist(),
                "log_values": self.nodes[log_id].values.tolist(),
            })
        return {
            **super().overview(),
            "head_count": len(heads),
            "fusion": {"heads": heads, "vector": fused.values.tolist()},
        }

    def _operand(self, node, channel, y, x, label, include_maps):
        if node.values.ndim == 1:
            value = node.values[channel].item()
            y, x = divmod(channel, _plane(node.values, channel).shape[1])
        else:
            value = node.values[channel, y, x].item()
        branch = {
            "label": label,
            "node": node.id,
            "channel": channel,
            "contribution": value,
            "point": {"y": y, "x": x},
        }
        if include_maps:
            tile = self._map(node.id, channel, None)
            branch.update(input=tile, output=tile)
        return branch

    def _pointwise(self, node, parent, result, include_maps):
        channel, y, x, value = (result[key] for key in ("channel", "y", "x", "value"))
        kind = node.kind
        if kind == "sigmoid":
            source = parent.values[channel].item()
            result.update(
                patch=[[source]],
                formula=f"1 ÷ (1 + exp(−({source:.9g}))) ≈ {value:.9g}",
                terms=_terms(input=source, output=value),
            )
            return
        if kind == "channel_sum":
            position = parent.values[:, y, x].double()
            source = result["source_channel"]
            total = position.sum().item()
            source_y, source_x = divmod(source, 32)
            result.update(
                patch=position.reshape(-1, 32).tolist(),
                source_point={"y": source_y, "x": source_x},
                connections=[{"channel": index, "contribution": item}
                             for index, item in enumerate(position.tolist())],
                formula=_sum_formula(f"{position.numel()} 个通道", total, None, value),
                terms=_terms(input=position[source].item(), sum=total, sample_count=position.numel()),
            )
            return
        if kind not in {"spatial_add", "multiply", "head_sum", "logsoftmax"}:
            return super()._pointwise(node, parent, result, include_maps)

        if kind == "spatial_add":
            labels = ("3×3 分支", "1×3 分支", "3×1 分支")
        elif kind == "multiply":
            labels = ("输入特征", "空间权重" if node.values.ndim == 3 else "通道权重")
        else:
            labels = tuple(f"头 {i + 1}" for i in range(len(node.parents)))

        branches = []
        for key, label in zip(node.parents, labels, strict=True):
            operand = self.nodes[key]
            operand_channel = 0 if operand.values.shape[0] == 1 else channel
            branches.append(self._operand(operand, operand_channel, y, x, label, include_maps))
        operands = [branch["contribution"] for branch in branches]
        result.update(branches=branches, patch=[operands])

        if kind == "logsoftmax":
            selected = node.parents.index(node.id.removesuffix(".logsoftmax") + ".output")
            denominator = torch.tensor(operands, dtype=torch.float64).logsumexp(0).item()
            sample = operands[selected]
            if include_maps:
                result["input"] = branches[selected]["input"]
            result.update(
                window=_window(0, selected),
                formula=f"{sample:.9g} − logsumexp(各头的同一特征) ≈ {value:.9g}",
                terms=_terms(input=sample, log_denominator=denominator),
            )
        elif kind == "multiply":
            feature, weight = operands
            result.update(
                formula=f"({feature:.9g}) × ({weight:.9g}) ≈ {value:.9g}",
                terms=_terms(input=feature, weight=weight, output=value),
            )
        else:
            result.update(
                formula=" + ".join(f"({part:.9g})" for part in operands) + f" ≈ {value:.9g}",
                terms=_terms(sum=sum(operands), sample_count=len(operands)),
            )
            if kind == "head_sum":
                result["vector"] = node.values.tolist()


def _verify(actual, expected, operation):
    expected = expected.to(actual)
    if actual.shape != expected.shape or not torch.allclose(actual, expected, rtol=1e-6, atol=1e-7):
        raise RuntimeError(f"DAN trace did not reproduce {operation}")


def _watch_head(head, prefix, backbone, nodes, add, watch, hooks):
    def attach(module, key, label, kind, *parents):
        watch(module, prefix + key, label, kind, "attention", *parents)

    spatial = head.sa
    reduce_conv, reduce_bn = spatial.conv1x1
    attach(reduce_conv, "reduce", "1×1 降维卷积", "conv", backbone)
    attach(reduce_bn, "reduce_bn", "降维 BN", "bn", prefix + "reduce")

    branch_bns = []
    for axis, block in (("3x3", spatial.conv_3x3), ("1x3", spatial.conv_1x3), ("3x1", spatial.conv_3x1)):
        conv, bn = block
        size = axis.replace("x", "×")
        attach(conv, "conv" + axis, size + " 卷积", "conv", prefix + "reduce_bn")
        attach(bn, "bn" + axis, size + " BN", "bn", prefix + "conv" + axis)
        branch_bns.append(prefix + "bn" + axis)

    def save_spatial_add(_module, args):
        total = args[0][0]
        first, second, third = (nodes[key].values for key in branch_bns)
        _verify(total, first + second + third, prefix + "spatial_add")
        add(prefix + "spatial_add", "三路加和", "spatial_add", "attention", tuple(branch_bns), total)

    def save_spatial_weights(_module, _args, output):
        weights = output.sum(dim=1, keepdim=True)[0]
        add(prefix + "spatial_weights", "空间权重", "channel_sum", "attention",
            (prefix + "spatial_relu",), weights)

    def check_spatial_scale(_module, args, output):
        features = args[0][0]
        weights = nodes[prefix + "spatial_weights"].values.to(features)
        _verify(output[0], features * weights, prefix + "spatial_scale")

    hooks.callback(spatial.relu.register_forward_pre_hook(save_spatial_add).remove)
    attach(spatial.relu, "spatial_relu", "空间 ReLU", "relu", prefix + "spatial_add")
    hooks.callback(spatial.relu.register_forward_hook(save_spatial_weights).remove)
    attach(spatial, "spatial_scale", "空间加权", "multiply", backbone, prefix + "spatial_weights")
    hooks.callback(spatial.register_forward_hook(check_spatial_scale).remove)

    channel = head.ca
    fc1, bn, relu, fc2, sigmoid = channel.attention
    attach(channel.gap, "gap", "GAP", "gap", prefix + "spatial_scale")
    attach(fc1, "channel_fc1", "通道降维", "fc", prefix + "gap")
    attach(bn, "channel_bn", "通道 BN", "bn", prefix + "channel_fc1")
    attach(relu, "channel_relu", "通道 ReLU", "relu", prefix + "channel_bn")
    attach(fc2, "channel_fc2", "通道扩展", "fc", prefix + "channel_relu")
    attach(sigmoid, "channel_weights", "通道权重", "sigmoid", prefix + "channel_fc2")
    attach(head, "output", "头输出", "multiply", prefix + "gap", prefix + "channel_weights")

    def check_head_output(_module, _args, output):
        pooled = nodes[prefix + "gap"].values
        weights = nodes[prefix + "channel_weights"].values
        _verify(output[0], pooled * weights, prefix + "output")

    hooks.callback(head.register_forward_hook(check_head_output).remove)
    return prefix + "output"


def _capture_head(model, batch, backbone, nodes, add, watch, hooks):
    if model.num_head < 1:
        raise ValueError("DAN requires at least one attention head")
    raw_keys = tuple(
        _watch_head(getattr(model, f"cat_head{i}"), f"cat_head{i}.", backbone, nodes, add, watch, hooks)
        for i in range(model.num_head)
    )
    observed = {}

    def save_fusion(_module, args):
        observed["fusion"] = args[0][0].detach().clone()

    def save_linear(_module, _args, output):
        observed["linear"] = output[0].detach().clone()

    def save_classifier_bn(_module, args, output):
        _verify(args[0][0], observed["linear"], "classifier BatchNorm input")
        observed["scores"] = output[0].detach().clone()

    hooks.callback(model.fc.register_forward_pre_hook(save_fusion).remove)
    hooks.callback(model.fc.register_forward_hook(save_linear).remove)
    hooks.callback(model.bn.register_forward_hook(save_classifier_bn).remove)
    scores, features, processed = model(batch)
    _verify(features[0], nodes[backbone].values, "backbone output")
    _verify(scores[0], observed["scores"], "classifier BatchNorm output")

    raw = torch.stack([nodes[key].values for key in raw_keys]).unsqueeze(0).to(processed)
    if model.num_head > 1:
        _verify(processed, raw.log_softmax(dim=1), "head-axis LogSoftmax")
        fusion_parents = tuple(key.removesuffix(".output") + ".logsoftmax" for key in raw_keys)
        low, high = processed.aminmax()
        head_scale = [min(0., low.item()), max(0., high.item())]
        for index, key in enumerate(fusion_parents):
            add(key, f"头 {index + 1} LogSoftmax", "logsoftmax", "fusion", raw_keys, processed[0, index])
            nodes[key].scale = head_scale
    else:
        _verify(processed, raw, "single-head passthrough")
        fusion_parents = raw_keys

    _verify(observed["fusion"], processed.sum(dim=1)[0], "head-axis sum")
    add("fusion", "头间求和", "head_sum", "fusion", fusion_parents, observed["fusion"])
    fused = nodes["fusion"]
    low, high = fused.range
    if low < 0. and high <= 0.:
        fused.scale = [low, 0.]
    add("fc", "Linear", "fc", "head", ("fusion",), observed["linear"], model.fc)
    add("class_bn", "分类 BN", "bn", "head", ("fc",), observed["scores"], model.bn)
    return scores, "class_bn"


def make_dan_trace(model, batch, rgb, checkpoint, *, mean=None, std=None):
    return _capture_trace(
        model, batch, rgb, checkpoint, mean=mean, std=std,
        capture_tail=_capture_head, trace_type=DANTrace,
    )
