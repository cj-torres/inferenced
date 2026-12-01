"""Stream traced PyTorch parameters into one local ONNX external-data file."""

def bind_parameters(graph_path, state, inputs, filename):
    import onnx
    from onnx import TensorProto, helper
    model = onnx.load(graph_path, load_external_data=False)
    # Keep weight bytes out of the graph protobuf, including the 2.27 GB XLM-R
    # checkpoint. Match each traced input to its original named tensor.
    with graph_path.with_name(filename).open('wb') as stream:
        for value in list(model.graph.input):
            if value.name in inputs:
                continue
            tensor = state[value.name].detach().cpu().contiguous().numpy()
            offset = stream.tell()
            stream.write(memoryview(tensor).cast('B'))
            initializer = TensorProto(name=value.name, dims=tensor.shape,
                                      data_type=helper.np_dtype_to_tensor_dtype(tensor.dtype),
                                      data_location=TensorProto.EXTERNAL)
            for k,v in {'location':filename,'offset':str(offset),'length':str(tensor.nbytes)}.items():
                initializer.external_data.add(key=k,value=v)
            model.graph.initializer.append(initializer)
            model.graph.input.remove(value)
    onnx.save_model(model,graph_path)
    onnx.checker.check_model(str(graph_path))
