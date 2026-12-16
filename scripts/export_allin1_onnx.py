"""Export the eight-fold Harmonix ensemble as a dynamic ONNX model."""

import argparse
import hashlib
import io
import importlib.machinery
import sys
import types
from pathlib import Path
from tempfile import TemporaryDirectory

import onnx
import numpy as np
from onnx import TensorProto, helper, numpy_helper
import onnxruntime as ort
import torch
from huggingface_hub import hf_hub_download
from omegaconf import OmegaConf

OUTPUTS = ("beat", "downbeat", "boundary", "function")
OPS = ("natten1dqkrpb", "natten1dav", "natten2dqkrpb", "natten2dav")
ATTENTION_DOMAIN = "studio.synkopa"
ATTENTION_OP = "NeighborhoodAttention"


def windows(length, kernel, dilation, device):
    positions = torch.arange(length, device=device)
    residue = positions % dilation
    first = torch.maximum(positions - (kernel // 2) * dilation, residue)
    last = length - 1 - (length - 1 - positions) % dilation
    first = torch.minimum(first, last - (kernel - 1) * dilation)
    keys = first[:, None] + torch.arange(kernel, device=device) * dilation
    bias = (keys - positions[:, None]) // dilation + kernel - 1
    return keys, bias


def gather_windows(x, keys):
    flat = x.flatten(2, -2)
    selected = flat.index_select(2, keys.flatten())
    return selected.reshape(*flat.shape[:2], *keys.shape, x.shape[-1])


def scores(query, key, rpb, keys, bias):
    logits = (query.flatten(2, -2).unsqueeze(-2) * gather_windows(key, keys)).sum(-1)
    biases = rpb.flatten(1).index_select(1, bias.flatten()).reshape(rpb.shape[0], *bias.shape)
    return (logits + biases).reshape(*query.shape[:-1], -1)


def values(attention, value, keys):
    weights = attention.flatten(2, -2).unsqueeze(-2)
    return (weights @ gather_windows(value, keys)).squeeze(-2).reshape_as(value)


def extent(size, minimum):
    if isinstance(size, torch.Tensor):
        return size.clamp_min(minimum)
    return max(size, minimum)


class WindowTables:
    # Share attention indices derived from the input shape across layers.
    def begin(self, spec):
        self.spec = spec
        self.tables = {}

    def table(self, is_2d, kernel, dilation, minimum):
        key = is_2d, kernel, dilation, minimum
        if key not in self.tables:
            width = extent(self.spec.shape[2], minimum)
            time, time_bias = windows(width, kernel, dilation, self.spec.device)
            if is_2d:
                height_size = extent(self.spec.shape[1], minimum)
                height, height_bias = windows(height_size, kernel, dilation, self.spec.device)
                shape = (height_size * width, kernel * kernel)
                indices = height[:, None, :, None] * width + time[None, :, None, :]
                bias = height_bias[:, None, :, None] * (2 * kernel - 1) + time_bias[None, :, None, :]
                time, time_bias = indices.reshape(shape), bias.reshape(shape)
            self.tables[key] = time, time_bias
        return self.tables[key]

    def end(self):
        self.tables.clear()
        self.spec = None


def reference_indices(position, length, kernel, dilation):
    lane = list(range(position % dilation, length, dilation))
    center = lane.index(position)
    start = min(max(center - kernel // 2, 0), len(lane) - kernel)
    return lane[start:start + kernel]


def reference(x, y, kernel, dilation, bias=None):
    """Slow direct enumeration of each query's shifted NATTEN neighbourhood."""
    import itertools

    sizes = x.shape[2:-1]
    result = []
    for query in itertools.product(*(range(size) for size in sizes)):
        axes = [reference_indices(i, n, kernel, dilation) for i, n in zip(query, sizes)]
        if bias is None:
            v = torch.stack([y[(..., *key, slice(None))] for key in itertools.product(*axes)], dim=-2)
            result.append((x[(..., *query, slice(None))].unsqueeze(-1) * v).sum(-2))
        else:
            q = x[(..., *query, slice(None))]
            row = []
            for key in itertools.product(*axes):
                offset = tuple((k - i) // dilation + kernel - 1 for k, i in zip(key, query))
                row.append((q * y[(..., *key, slice(None))]).sum(-1) + bias[(slice(None), *offset)])
            result.append(torch.stack(row, dim=-1))
    return torch.stack(result, dim=2).reshape(*x.shape[:2], *sizes, -1)


def reference_scores(query, key, bias, kernel, dilation):
    return reference(query, key, kernel, dilation, bias)


def load_upstream(checkout, cache):
    package = types.ModuleType("allin1")
    package.__path__ = [str(checkout / "src" / "allin1")]
    package.__spec__ = importlib.machinery.ModuleSpec("allin1", loader=None, is_package=True)
    sys.modules["allin1"] = package
    try:
        from natten import functional
        original = tuple(getattr(functional, name) for name in OPS)
        reference_name = "native NATTEN"
    except (ImportError, AttributeError, OSError):
        original = (reference_scores, reference, reference_scores, reference)
        functional = types.ModuleType("natten.functional")
        for name, operation in zip(OPS, original):
            setattr(functional, name, operation)
        sys.modules["natten.functional"] = functional
        reference_name = "slow NATTEN definition"
    from allin1.models import dinat
    from allin1.models.loaders import AllInOne, Ensemble, NAME_TO_FILE

    folds = []
    for fold in range(8):
        filename = NAME_TO_FILE[f"harmonix-fold{fold}"]
        path = hf_hub_download("taejunkim/allinone", filename, revision="379e5fd", cache_dir=cache)
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        model = AllInOne(OmegaConf.create(checkpoint["config"]))
        model.load_state_dict(checkpoint["state_dict"])
        folds.append(model)
    return dinat, Ensemble(torch.nn.ModuleList(folds)).eval(), reference_name


def replace_attention(dinat, network):
    def dynamic_pad1(layer, x, frames):
        tail = x.new_zeros((x.shape[0], layer.window_size, x.shape[-1]))
        return torch.cat((x, tail), dim=1)[:, :extent(frames, layer.window_size)], (0, 0, 0, 1)

    def dynamic_pad2(layer, x, height, width):
        width_tail = x.new_zeros((*x.shape[:2], layer.window_size, x.shape[-1]))
        padded = torch.cat((x, width_tail), dim=2)[:, :, :extent(width, layer.window_size)]
        height_tail = padded.new_zeros((x.shape[0], layer.window_size, padded.shape[2], x.shape[-1]))
        padded = torch.cat((padded, height_tail), dim=1)
        return padded[:, :extent(height, layer.window_size)], (0, 0, 0, 1, 0, 1)

    dinat.DinatLayer1d.maybe_pad = dynamic_pad1
    dinat.DinatLayer2d.maybe_pad = dynamic_pad2
    network.windows = WindowTables()

    def attach(attention, is_2d, minimum):
        def table(kernel, dilation):
            return network.windows.table(is_2d, kernel, dilation, minimum)

        def score(query, key, rpb, kernel, dilation):
            keys, bias = table(kernel, dilation)
            return scores(query, key, rpb, keys, bias)

        def value(weights, vectors, kernel, dilation):
            keys, _ = table(kernel, dilation)
            return values(weights, vectors, keys)

        attention.nattendqkrpb = score
        attention.nattendav = value

    for layer in network.modules():
        if isinstance(layer, (dinat.DinatLayer1d, dinat.DinatLayer2d)):
            is_2d = isinstance(layer, dinat.DinatLayer2d)
            for module in (layer.attention, layer.attention2):
                if module is not None:
                    attach(module.self, is_2d, layer.window_size)


class Logits(torch.nn.Module):
    def __init__(self, ensemble):
        super().__init__()
        self.ensemble = ensemble
        self.windows = None

    def forward(self, spec):
        if self.windows is not None:
            self.windows.begin(spec)
        try:
            output = self.ensemble(spec)
        finally:
            if self.windows is not None:
                self.windows.end()
        return output.logits_beat, output.logits_downbeat, output.logits_section, output.logits_function


def attention_function():
    def constant(name, values):
        return helper.make_node("Constant", [], [name],
                                value=numpy_helper.from_array(np.array(values, dtype=np.int64)))

    def node(op, inputs, output, **attributes):
        return helper.make_node(op, inputs, [output], **attributes)

    return helper.make_function(
        ATTENTION_DOMAIN, ATTENTION_OP,
        ["query", "key", "value", "bias", "keys", "offsets"], ["output"],
        [
            constant("flat_shape", [0, 0, -1, 12]),
            constant("row_axis", [-2]),
            constant("last_axis", [-1]),
            node("Reshape", ["query", "flat_shape"], "query_flat"),
            node("Reshape", ["key", "flat_shape"], "key_flat"),
            node("Reshape", ["value", "flat_shape"], "value_flat"),
            node("Unsqueeze", ["query_flat", "row_axis"], "query_rows"),
            node("Gather", ["key_flat", "keys"], "key_windows", axis=2),
            node("Mul", ["query_rows", "key_windows"], "product"),
            node("ReduceSum", ["product", "last_axis"], "dots", keepdims=0),
            node("Gather", ["bias", "offsets"], "biases", axis=1),
            node("Add", ["dots", "biases"], "logits"),
            node("Softmax", ["logits"], "weights", axis=-1),
            node("Unsqueeze", ["weights", "row_axis"], "weight_rows"),
            node("Gather", ["value_flat", "keys"], "value_windows", axis=2),
            node("MatMul", ["weight_rows", "value_windows"], "weighted"),
            node("Shape", ["query"], "shape"),
            node("Reshape", ["weighted", "shape"], "output"),
        ],
        [helper.make_opsetid("", 17)],
    )


def fuse_attention(graph, expected_count):
    # Fuse traced attention subgraphs while preserving padding and projections.
    producers = {output: node for node in graph.node for output in node.output}
    consumers = {}
    for node in graph.node:
        for name in node.input:
            consumers.setdefault(name, []).append(node)

    def require(node, op):
        if node.op_type != op:
            raise ValueError(f"expected {op} in attention trace at {node.name}, got {node.op_type}")
        return node

    def unwrap(name, *ops):
        for op in ops:
            name = require(producers[name], op).input[0]
        return name

    replacements = {}
    for node in graph.node:
        if not (node.op_type == "MatMul" and node.name.endswith("/self/MatMul")):
            continue
        scores_output = unwrap(node.input[0], "Unsqueeze", "Reshape", "Softmax", "Reshape")
        dots, biases = require(producers[scores_output], "Add").input
        query_rows, key_rows = require(producers[unwrap(dots, "ReduceSum")], "Mul").input
        key_gather = require(producers[unwrap(key_rows, "Reshape")], "Gather")
        value_gather = require(producers[unwrap(node.input[1], "Reshape")], "Gather")
        bias_gather = require(producers[unwrap(biases, "Reshape")], "Gather")
        if key_gather.input[1] != value_gather.input[1]:
            raise ValueError("attention keys and values use different windows")
        (squeeze,) = consumers[node.output[0]]
        (output,) = consumers[require(squeeze, "Squeeze").output[0]]
        replacements[require(output, "Reshape").output[0]] = helper.make_node(
            ATTENTION_OP,
            [
                unwrap(query_rows, "Unsqueeze", "Reshape"),
                unwrap(key_gather.input[0], "Reshape"),
                unwrap(value_gather.input[0], "Reshape"),
                bias_gather.input[0],
                unwrap(key_gather.input[1], "Reshape"),
                unwrap(bias_gather.input[1], "Reshape"),
            ],
            list(output.output), name=node.name, domain=ATTENTION_DOMAIN,
        )
    if len(replacements) != expected_count:
        raise ValueError(f"expected {expected_count} attention blocks, found {len(replacements)}")

    needed = {value.name for value in graph.output}
    kept = []
    for node in reversed(graph.node):
        if needed.intersection(node.output):
            node = replacements.get(node.output[0], node)
            needed.update(node.input)
            kept.append(node)
    del graph.node[:]
    graph.node.extend(reversed(kept))


def ensemble_graph(dinat, ensemble, sample):
    # Trace one fold; an ONNX Loop averages logits across checkpoints.
    fold = Logits(ensemble.models[0]).eval()
    replace_attention(dinat, fold)
    stream = io.BytesIO()
    torch.onnx.export(
        fold, (sample,), stream, opset_version=17, dynamo=False,
        export_params=False, keep_initializers_as_inputs=True, do_constant_folding=False,
        input_names=["spectrogram"], output_names=list(OUTPUTS),
        dynamic_axes={"spectrogram": {2: "time"}, "beat": {1: "time"},
                      "downbeat": {1: "time"}, "boundary": {1: "time"}, "function": {2: "time"}},
    )
    template = onnx.load_model_from_string(stream.getvalue())
    graph = template.graph
    count = sum(isinstance(layer, (dinat.NeighborhoodAttention1d, dinat.NeighborhoodAttention2d))
                for layer in fold.modules())
    fuse_attention(graph, count)
    state = [model.state_dict() for model in ensemble.models]
    initializers = [
        numpy_helper.from_array(np.array(len(state), dtype=np.int64), "fold_count"),
        numpy_helper.from_array(np.array(len(state), dtype=np.float32), "divisor"),
        numpy_helper.from_array(np.array(True), "iterate"),
        numpy_helper.from_array(np.array([0, 2], dtype=np.int64), "scalar_head_axes"),
        numpy_helper.from_array(np.array([0], dtype=np.int64), "batch_axis"),
        numpy_helper.from_array(np.array([2], dtype=np.int64), "time_axis"),
        numpy_helper.from_array(np.array([ensemble.models[0].cfg.data.num_labels], dtype=np.int64), "classes"),
    ]
    body_nodes = []
    for weight in graph.input[1:]:
        parameter = weight.name.removeprefix("ensemble.")
        packed = torch.stack([fold_state[parameter] for fold_state in state]).numpy()
        name = f"stacked.{parameter}"
        initializers.append(numpy_helper.from_array(packed, name))
        body_nodes.append(helper.make_node("Gather", [name, "fold_index"], [weight.name], axis=0))
    outputs = {"beat": [1, "time"], "downbeat": [1, "time"],
               "boundary": [1, "time"], "function": [1, ensemble.models[0].cfg.data.num_labels, "time"]}
    rename = {name: f"fold.{name}" for name in outputs}
    for node in graph.node:
        for i, name in enumerate(node.input):
            node.input[i] = rename.get(name, name)
        for i, name in enumerate(node.output):
            node.output[i] = rename.get(name, name)
        body_nodes.append(node)
    body_inputs = [
        helper.make_tensor_value_info("fold_index", TensorProto.INT64, []),
        helper.make_tensor_value_info("condition", TensorProto.BOOL, []),
    ]
    body_outputs = [helper.make_tensor_value_info("keep_going", TensorProto.BOOL, [])]
    body_nodes.append(helper.make_node("Identity", ["condition"], ["keep_going"]))
    for name, shape in outputs.items():
        body_inputs.append(helper.make_tensor_value_info(f"previous.{name}", TensorProto.FLOAT, shape))
        body_outputs.append(helper.make_tensor_value_info(f"next.{name}", TensorProto.FLOAT, shape))
        body_nodes.append(helper.make_node("Add", [f"previous.{name}", f"fold.{name}"], [f"next.{name}"]))
    body = helper.make_graph(body_nodes, "Harmonix fold", body_inputs, body_outputs, initializer=list(graph.initializer))
    nodes = [
        helper.make_node("Shape", ["spectrogram"], ["input_shape"]),
        helper.make_node("Gather", ["input_shape", "scalar_head_axes"], ["scalar_head_shape"], axis=0),
        helper.make_node("Gather", ["input_shape", "batch_axis"], ["batch_shape"], axis=0),
        helper.make_node("Gather", ["input_shape", "time_axis"], ["time_shape"], axis=0),
        helper.make_node("Concat", ["batch_shape", "classes", "time_shape"], ["function_shape"], axis=0),
        helper.make_node("ConstantOfShape", ["scalar_head_shape"], ["scalar_zero"]),
        helper.make_node("ConstantOfShape", ["function_shape"], ["function_zero"]),
        helper.make_node("Loop", ["fold_count", "iterate", "scalar_zero", "scalar_zero", "scalar_zero", "function_zero"],
                         [f"sum.{name}" for name in outputs], body=body),
    ]
    nodes.extend(helper.make_node("Div", [f"sum.{name}", "divisor"], [name]) for name in outputs)
    output_info = [helper.make_tensor_value_info(name, TensorProto.FLOAT, shape) for name, shape in outputs.items()]
    combined = helper.make_graph(nodes, "Harmonix ensemble", [graph.input[0]], output_info, initializer=initializers)
    return helper.make_model(
        combined, opset_imports=[*template.opset_import, helper.make_opsetid(ATTENTION_DOMAIN, 1)],
        ir_version=template.ir_version, functions=[attention_function()],
    )


def parity(expected, actual, description):
    if len(expected) != len(OUTPUTS) or len(actual) != len(OUTPUTS):
        raise ValueError(f"{description}: unexpected output count")
    differences = {}
    for name, a, b in zip(OUTPUTS, expected, actual):
        b = torch.as_tensor(b)
        if a.shape != b.shape:
            raise ValueError(f"{description}: {name} shape mismatch")
        difference = float((a - b).abs().max())
        if not difference < 1e-4:
            raise ValueError(f"{description}: {name} logit difference {difference}")
        differences[name] = difference
    print(f"{description}: {differences}", flush=True)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.manual_seed(507)
    dinat, ensemble, reference_name = load_upstream(args.upstream, args.cache)
    network = Logits(ensemble).eval()
    cases = [torch.rand(1, 4, length, 81) for length in (7, 91)]
    expected = [network(spec) for spec in cases]
    replace_attention(dinat, network)
    for spec, logits in zip(cases, expected):
        parity(logits, network(spec), f"{reference_name}, T={spec.shape[2]}")
    model = ensemble_graph(dinat, ensemble, cases[-1])
    replace_attention(dinat, network)
    item = model.metadata_props.add()
    item.key = "threshold_downbeat"
    item.value = str(ensemble.cfg.best_threshold_downbeat)
    onnx.checker.check_model(model)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    with TemporaryDirectory(dir=args.output.parent) as directory:
        temporary = Path(directory) / args.output.name
        onnx.save(model, temporary)
        session = ort.InferenceSession(str(temporary), options, providers=["CPUExecutionProvider"])
        try:
            for spec in [*cases, *(torch.rand(1, 4, size, 81) for size in (701, 10301))]:
                parity(network(spec), session.run(None, {"spectrogram": spec.numpy()}), f"ONNX Runtime, T={spec.shape[2]}")
        finally:
            del session
        temporary.replace(args.output)
    with args.output.open("rb") as model_file:
        print(f"{args.output.stat().st_size} bytes, SHA-256 {hashlib.file_digest(model_file, 'sha256').hexdigest()}")


if __name__ == "__main__":
    main()
