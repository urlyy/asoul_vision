import unittest

import numpy as np
import onnxruntime as ort

try:
    from onnx import TensorProto, helper, numpy_helper
    from onnxruntime.capi._pybind_state import quantize_matmul_8bits
except ImportError:
    quantize_matmul_8bits = None


@unittest.skipIf(quantize_matmul_8bits is None, "requires ONNX and ONNX Runtime 1.26")
class QuantizeTests(unittest.TestCase):
    def test_only_constant_backbone_projections_are_packed(self):
        from tools.quantize_outfits import quantize_backbone

        rng = np.random.default_rng(123)
        weight = rng.normal(size=(64, 32)).astype(np.float32)
        head = np.eye(32, dtype=np.float32)
        graph = helper.make_graph(
            [
                helper.make_node("MatMul", ["x", "w"], ["features"], name="/layer.0/mlp/MatMul"),
                helper.make_node("MatMul", ["features", "head"], ["scores"], name="/head/MatMul"),
            ],
            "test",
            [helper.make_tensor_value_info("x", TensorProto.FLOAT, ["batch", 64])],
            [helper.make_tensor_value_info("scores", TensorProto.FLOAT, ["batch", 32])],
            [numpy_helper.from_array(weight, "w"), numpy_helper.from_array(head, "head")],
        )
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=9)
        self.assertEqual(quantize_backbone(model), 1)
        self.assertEqual([n.op_type for n in model.graph.node], ["MatMulNBits", "MatMul"])
        np.testing.assert_array_equal(numpy_helper.to_array(model.graph.initializer[1]), head)
        session = ort.InferenceSession(model.SerializeToString(), providers=["CPUExecutionProvider"])
        for batch in (1, 4):
            x = rng.normal(size=(batch, 64)).astype(np.float32)
            actual = session.run(None, {"x": x})[0]
            expected = x @ weight
            self.assertLess(np.linalg.norm(actual - expected) / np.linalg.norm(expected), 0.03)
        with self.assertRaises(ValueError):
            quantize_backbone(model)
