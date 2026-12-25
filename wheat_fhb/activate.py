import json,os,hashlib,torch,tensorrt as trt
from pathlib import Path
def sha(f):return hashlib.sha256(Path(f).read_bytes()).hexdigest()
report=json.loads(Path('check-fp16/check.json').read_text())
assert report['passed'] and not Path('official.engine').exists()
os.rename('candidate-fp16.engine','official.engine')
info=dict(backend='TensorRT',device=torch.cuda.get_device_name(0),trt=trt.__version__,precision='fp16',install=str(Path.cwd()),onnx=sha('official.onnx'),engine=sha('official.engine'),**report)
Path('installed.json').write_text(json.dumps(info,indent=2))
print(info['device'],info['precision'])
