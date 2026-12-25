"""Run on the Jetson in a fresh installation directory."""
import sys,json,shutil,subprocess,hashlib,os,platform
from pathlib import Path
ROOT=Path(__file__).resolve().parent
os.chdir(ROOT)
def run():
    if platform.machine()!='aarch64' or 'Jetson' not in Path('/proc/device-tree/model').read_text():
        raise RuntimeError('Not a Jetson')
    import torch, tensorrt as trt, cv2, numpy
    if not torch.cuda.is_available():raise RuntimeError('CUDA unavailable')
    if trt.__version__.split('.')[0]!='8': raise RuntimeError('This deployment expects TensorRT 8.x')
    dev=torch.cuda.get_device_name(0)
    print('GPU:',dev,'TensorRT:',trt.__version__, 'torch:',torch.__version__,flush=True)
    from wfd import verify
    verify()
    exe=shutil.which('trtexec') or '/usr/src/tensorrt/bin/trtexec'
    if not Path(exe).is_file():raise RuntimeError('Missing trtexec')
    if Path('official.engine').exists():raise RuntimeError('Choose a new directory for new engines')
    for mode in ['fp16','fp32']:
        engine='candidate-'+mode+'.engine'
        args=[exe,'--onnx=official.onnx','--workspace=1024','--saveEngine='+engine,'--buildOnly']
        if mode=='fp16':args+=['--fp16']
        print('Building',mode,'on the Jetson. This may take several minutes.',flush=True)
        log=Path('build-'+mode+'.log')
        with log.open('w') as out:
            built=subprocess.run(args,stdout=out,stderr=subprocess.STDOUT)
        if built.returncode or not Path(engine).is_file():
            print(log.read_text(errors='replace')[-1700:],flush=True)
            continue
        checked=subprocess.run([sys.executable,'-Bu','smoke.py','--engine',engine,'--out','check-'+mode])
        if checked.returncode:continue
        report=json.loads(Path('check-'+mode,'check.json').read_text())
        if not report['passed']:continue
        os.rename(engine,'official.engine')
        info=dict(backend='TensorRT',device=dev,trt=trt.__version__,precision=mode,install=str(ROOT),
            onnx=hashlib.sha256(Path('official.onnx').read_bytes()).hexdigest(),
            engine=hashlib.sha256(Path('official.engine').read_bytes()).hexdigest(),**report)
        Path('installed.json').write_text(json.dumps(info,indent=2))
        print('WFD_READY',str(ROOT),mode,flush=True)
        return
    raise RuntimeError('No verified engine. See build-*.log and check-*/check.json')
if __name__=='__main__':run()
