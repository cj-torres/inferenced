"""Reference-worker export of FP32 PyTorch graphs and streamed ONNX external data."""


def export_with_weights(wrapper, feeds, names, output_name, folder, *, dynamic_axes=None):
    import onnx
    import torch
    from onnx import external_data_helper

    target = folder / 'model.onnx'
    # Keep parameters out of the protobuf throughout export, including for
    # XLM-R large whose FP32 weights exceed the 2 GiB protobuf limit.
    torch.onnx.export(wrapper, feeds, str(target), input_names=names, output_names=[output_name],
                      opset_version=17, export_params=False, do_constant_folding=False, dynamo=False,
                      dynamic_axes=dynamic_axes)
    graph = onnx.load(target, load_external_data=False)
    state = wrapper.state_dict()
    with (folder / 'weights.bin').open('wb') as weights:
        for operand in list(graph.graph.input):
            if operand.name in names:
                continue
            array = state[operand.name].detach().numpy()
            tensor = onnx.TensorProto(name=operand.name, dims=list(array.shape),
                                      data_type=onnx.helper.np_dtype_to_tensor_dtype(array.dtype), raw_data=b'')
            external_data_helper.set_external_data(tensor, 'weights.bin', offset=weights.tell(), length=array.nbytes)
            tensor.ClearField('raw_data')
            array.tofile(weights)
            graph.graph.initializer.append(tensor)
            graph.graph.input.remove(operand)
    onnx.save(graph, target)
