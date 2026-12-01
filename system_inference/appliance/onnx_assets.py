"""Operator-side validation of ONNX external data before serving publication."""
from pathlib import Path
from ..protocol import Fault


def validate(model):
    import onnx
    root=Path(model['artifact_path']);files={f['path']:f for f in model['artifact_manifest']}
    def tensor(value,folder):
        if value.data_location!=onnx.TensorProto.EXTERNAL:return
        fields={item.key:item.value for item in value.external_data}
        location=Path(fields.get('location',''))
        if not str(location) or location.is_absolute() or '..' in location.parts:raise Fault('PROFILE_MISMATCH','Network external data escapes its sealed artifacts')
        relative=(folder/location).as_posix()
        if relative not in files:raise Fault('PROFILE_MISMATCH','Network references unsealed external data')
        try:
            offset=int(fields.get('offset',0));length=int(fields.get('length',files[relative]['size']-offset))
        except ValueError:raise Fault('PROFILE_MISMATCH','Invalid external tensor byte range') from None
        if offset<0 or length<0 or offset+length>files[relative]['size']:raise Fault('PROFILE_MISMATCH','External tensor exceeds its sealed file')
    def graph(value,folder):
        for t in value.initializer:tensor(t,folder)
        for t in value.sparse_initializer:tensor(t.values,folder);tensor(t.indices,folder)
        for node in value.node:
            for attr in node.attribute:
                if attr.type==onnx.AttributeProto.TENSOR:tensor(attr.t,folder)
                elif attr.type==onnx.AttributeProto.TENSORS:
                    for t in attr.tensors:tensor(t,folder)
                elif attr.type==onnx.AttributeProto.GRAPH:graph(attr.g,folder)
                elif attr.type==onnx.AttributeProto.GRAPHS:
                    for g in attr.graphs:graph(g,folder)
    for relative in model['networks'].values():
        if relative not in files:raise Fault('PROFILE_MISMATCH','Network graph is absent from its sealed manifest')
        value=onnx.load(str(root/relative),load_external_data=False)
        graph(value.graph,Path(relative).parent)
        onnx.checker.check_model(str(root/relative))
