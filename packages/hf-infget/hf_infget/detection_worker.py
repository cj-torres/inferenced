"""Export the pinned ADetailer detection and instance segmentation networks."""
from importlib.metadata import version
import json


def build(source, output):
    import numpy as np
    import onnxruntime as ort
    import torch
    from torch import nn
    from ultralytics.nn.modules.block import ADown, Bottleneck, C2f, DFL, Proto, RepBottleneck, RepCSP, RepNCSPELAN4, SPPELAN, SPPF
    from ultralytics.nn.modules.conv import Concat, Conv, RepConv
    from ultralytics.nn.modules.head import Detect, Segment
    from ultralytics.nn.tasks import DetectionModel, SegmentationModel
    from ultralytics.utils import IterableSimpleNamespace
    from ultralytics.utils.loss import BboxLoss, v8DetectionLoss
    from ultralytics.utils.tal import TaskAlignedAssigner

    if version("ultralytics") != "8.4.224":
        raise ValueError("This detector recipe uses ultralytics 8.4.224")

    def detection_forward(cls, name):
        if cls is Detect and name == "forward":
            return Detect.forward
        raise ValueError("Unexpected attribute in serialized detector")

    classes = [nn.SiLU, nn.BatchNorm2d, nn.ModuleList, nn.Sequential, nn.Conv2d, nn.ConvTranspose2d,
               nn.Identity, nn.BCEWithLogitsLoss, nn.MaxPool2d, nn.Upsample, ADown, Bottleneck, C2f, Concat,
               Conv, DFL, Detect, Proto, RepBottleneck, RepConv, RepCSP, RepNCSPELAN4, Segment, SPPELAN,
               SPPF, DetectionModel, SegmentationModel, IterableSimpleNamespace, BboxLoss, v8DetectionLoss,
               TaskAlignedAssigner, (detection_forward, "builtins.getattr")]
    torch.set_num_threads(2)
    tensors = [torch.zeros(1, 3, 640, 640), torch.rand(1, 3, 640, 640, generator=torch.Generator().manual_seed(41))]
    settings = ort.SessionOptions()
    settings.intra_op_num_threads = 2
    reports = {}
    for path in sorted(source.glob("*.pt")):
        with torch.serialization.safe_globals(classes):
            archive = torch.load(path, map_location="cpu", weights_only=True)
        model = archive.get("ema") or archive["model"]
        if type(model) not in (DetectionModel, SegmentationModel):
            raise ValueError("Unrecognized detector checkpoint")
        model.float().eval()
        head = model.model[-1]
        if type(head) not in (Detect, Segment):
            raise ValueError("Unsupported detector head")
        outputs = ["detections", "mask_prototypes"] if type(head) is Segment else ["detections"]
        head.export = False
        with torch.inference_mode():
            reference = []
            for sample in tensors:
                decoded, _ = model(sample)
                arrays = list(decoded) if isinstance(decoded, tuple) else [decoded]
                reference.append([a.detach().numpy().copy() for a in arrays])
            head.export, head.format = True, "onnx"
            graph = output / (path.stem + ".onnx")
            torch.onnx.export(model, (tensors[0],), str(graph), opset_version=17, dynamo=False,
                              input_names=["images"], output_names=outputs, external_data=False)
        session = ort.InferenceSession(str(graph), settings, providers=["CPUExecutionProvider"])
        maximum = 0.0
        for sample, expected in zip(tensors, reference, strict=True):
            actual = session.run(outputs, {"images": sample.numpy()})
            for a, b in zip(actual, expected, strict=True):
                if a.shape != b.shape or not np.isfinite(a).all() or not np.allclose(a, b, rtol=2e-4, atol=1e-3):
                    raise ValueError(f"Native and ONNX predictions differ for {path.name}")
                maximum = max(maximum, float(np.abs(a - b).max()))
        reports[graph.name] = {"classes": model.names, "outputs": outputs, "maximum_absolute_error": maximum}
        del model, archive, session
    if not reports:
        raise ValueError("No reviewed detectors in source")
    return {"native_engine": "ultralytics " + version("ultralytics"), "input": "FP32 RGB NCHW [1,3,640,640], range 0 to 1",
            "postprocessing": "Decoded xywh boxes and class scores before NMS; segmentation heads also return mask coefficients and prototypes.",
            "fixtures_per_graph": len(tensors), "networks": reports}
