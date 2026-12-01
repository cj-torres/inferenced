"""Runtime provider boundary; task preprocessing is deliberately absent.

All providers own native sessions, graph placement evidence and cancellation.
Device discovery/accounting lives in hardware.py and is independent of tasks.
"""
from pathlib import Path
from .registry import fail, strict_json


class ONNXBackend:
    provider = 'CPUExecutionProvider'

    @classmethod
    def device_mounts(cls, execution):
        return []

    def __init__(self, entry):
        import onnxruntime as ort
        self.ort, self.execution = ort, entry['execution']
        provider = self.execution['provider']
        if provider not in ort.get_available_providers():
            fail('Certified runtime provider is unavailable', 'BACKEND_UNAVAILABLE')
        ort.disable_telemetry_events()
        options = ort.SessionOptions()
        options.intra_op_num_threads = self.execution['intra_op_threads']
        options.inter_op_num_threads = self.execution['inter_op_threads']
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        options.graph_optimization_level = getattr(ort.GraphOptimizationLevel,self.execution["graph_optimization"])
        options.log_severity_level = 4
        accelerated = self.execution['device']['type'] != 'cpu'
        allow_cpu = self.execution.get('cpu_graph_fallback', 'deny') == 'allow'
        options.add_session_config_entry('session.disable_cpu_ep_fallback', '1' if accelerated and not allow_cpu else '0')
        self.prepare_libraries()
        options.enable_profiling = accelerated
        options.profile_file_prefix = '/tmp/system-inference-placement'
        providers = [(provider, self.execution['provider_options'])]
        if accelerated and allow_cpu: providers.append('CPUExecutionProvider')
        self.session = ort.InferenceSession(str(Path(entry['bundle_path']) / entry['bundle_manifest']['graph']['path']), sess_options=options, providers=providers)
        self.session.disable_fallback()  # Native EP failure cannot silently replace the session.
        expected = [provider] + (['CPUExecutionProvider'] if accelerated and allow_cpu else [])
        actual = self.session.get_providers()
        # ORT can register the CPU EP even when CPU graph assignment is disabled.
        # The graph trace, not this registration list, proves strict placement.
        if actual != expected and not (accelerated and not allow_cpu and actual == [provider,'CPUExecutionProvider']):
            fail('Runtime silently changed requested providers')
        self.placement = {'provider':provider, 'cpu_graph_nodes':None, 'verified':not accelerated}

    def prepare_libraries(self):
        pass

    def run(self, outputs, inputs, options=None):
        return self.session.run(outputs, inputs, options)

    def new_run(self):
        return self.ort.RunOptions()

    def cancel(self, options):
        options.terminate = True

    def verify_placement(self):
        if self.execution['device']['type'] == 'cpu': return self.placement
        path = Path(self.session.end_profiling())
        try:
            if path.stat().st_size > 64*1024**2: fail('Placement trace exceeds bound')
            events = strict_json(path.read_bytes())
            nodes = {(e.get('name'), e.get('args',{}).get('provider')) for e in events if e.get('cat') == 'Node' and e.get('args',{}).get('provider')}
            observed = {provider for _,provider in nodes}
            allowed = {self.provider} | ({'CPUExecutionProvider'} if self.execution.get('cpu_graph_fallback') == 'allow' else set())
            if self.provider not in observed or observed - allowed:
                fail('Actual graph execution violates placement requirement')
            self.placement = {'provider':self.provider, 'cpu_graph_nodes':sum(p=='CPUExecutionProvider' for _,p in nodes), 'verified':True}
            return self.placement
        finally:
            path.unlink(missing_ok=True)


class CUDABackend(ONNXBackend):
    provider = 'CUDAExecutionProvider'

    def prepare_libraries(self):
        self.ort.preload_dlls()

    @classmethod
    def device_mounts(cls, execution):
        index = execution['provider_options']['device_id']
        return [('device', p) for p in ('/dev/nvidiactl','/dev/nvidia-uvm','/dev/nvidia'+str(index))] + [('readonly','/sys')]


class OpenVINOBackend(ONNXBackend):
    """NPU provider adapter; unavailable until a device/execution is certified.

This adapter does not install a runtime or claim tested NPU hardware support.
"""
    provider = 'OpenVINOExecutionProvider'

    @classmethod
    def device_mounts(cls, execution):
        name = execution['device']['id']
        if not name.startswith('accel') or not name[5:].isdigit(): fail('Invalid certified NPU device')
        return [('device','/dev/accel/'+name), ('readonly','/sys')]


BACKENDS = {c.provider:c for c in (ONNXBackend,CUDABackend,OpenVINOBackend)}


def backend_for(execution):
    cls = BACKENDS.get(execution['provider'])
    if cls is None: fail('Provider adapter is unavailable','BACKEND_UNAVAILABLE')
    return cls
