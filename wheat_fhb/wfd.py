"""WFD v1.15: BGR input, two-class detections, optional instance masks."""
from pathlib import Path
import json, hashlib
import numpy as np
import cv2

HERE=Path(__file__).resolve().parent
MODEL=HERE/'official.onnx'
NAMES=('scab','spike')
SHAPES={'images':(1,3,640,640),'pred':(1,38,8400),'proto':(1,32,160,160)}
def verify():
    digest=hashlib.sha256(MODEL.read_bytes()).hexdigest()
    if digest!='e02c92d0f01095b8c3e82d81ae55db6fd0384e49cc713c85c7377c32d3df8ccf':
        raise RuntimeError('Unexpected ONNX checksum')
class TRT:
    def __init__(self,engine=None):
        import torch, tensorrt as trt
        verify()
        self.torch=torch
        torch.cuda.set_device(0)
        self.logger=trt.Logger(trt.Logger.WARNING)
        trt.init_libnvinfer_plugins(self.logger,'')
        self.runtime=trt.Runtime(self.logger)
        if engine is None:engine=HERE/'official.engine'
        net=self.net=self.runtime.deserialize_cuda_engine(Path(engine).read_bytes())
        if net is None:raise RuntimeError('Build the engine on this Jetson again')
        self.ctx=net.create_execution_context()
        if self.ctx is None:raise RuntimeError('TensorRT context unavailable')
        self.stream=torch.cuda.current_stream()
        self.mem={}
        self.ptr=[]
        for i in range(net.num_bindings):
            key=net.get_binding_name(i)
            shape=tuple(net.get_binding_shape(i))
            if SHAPES.get(key)!=shape or net.binding_is_input(i)!=(key=='images'):raise ValueError((key,shape))
            dtype={trt.float32:torch.float32,trt.float16:torch.float16}[net.get_binding_dtype(i)]
            self.mem[key]=torch.empty(shape,dtype=dtype,device='cuda:0')
            self.ptr.append(self.mem[key].data_ptr())
        if set(self.mem)!=set(SHAPES):raise ValueError('Invalid engine bindings')
    def __call__(self,x):
        with self.torch.cuda.stream(self.stream):
            self.mem['images'].copy_(self.torch.from_numpy(x))
            if not self.ctx.execute_async_v2(self.ptr,self.stream.cuda_stream):
                raise RuntimeError('TensorRT execution failed')
            return [self.mem[n].float().cpu().numpy() for n in ('pred','proto')]
class CPU:
    def __init__(self):
        import onnxruntime as ort
        verify()
        opt=ort.SessionOptions()
        opt.intra_op_num_threads=4
        self.session=ort.InferenceSession(str(MODEL),opt,providers=['CPUExecutionProvider'])
    def __call__(self,x):
        return self.session.run(['pred','proto'],{'images':x})
def inputs(frame):
    h,w=frame.shape[:2]
    r=640/max(h,w)
    a,b=round(w*r),round(h*r)
    x,y=(640-a)//2,(640-b)//2
    im=np.full((640,640,3),114,np.uint8)
    im[y:y+b,x:x+a]=cv2.resize(frame,(a,b))
    return np.ascontiguousarray(im[:,:,::-1].transpose(2,0,1)[None],dtype=np.float32)/255.,(r,x,y,a,b)
def overlap(box,boxes):
    cross=np.maximum(np.minimum(box[2:],boxes[:,2:])-np.maximum(box[:2],boxes[:,:2]),0).prod(1)
    return cross/(np.prod(box[2:]-box[:2])+np.prod(boxes[:,2:]-boxes[:,:2],axis=1)-cross+1e-8)
def decode(raw,meta,shape,conf=.5,iou=.7):
    if raw.shape!=SHAPES['pred'] or not np.isfinite(raw).all():raise ValueError('Invalid predictions')
    r,x,y,a,b=meta
    h,w=shape[:2]
    p=raw[0].T
    cls=np.argmax(p[:,4:6],1)
    scores=p[np.arange(len(cls)),cls+4]
    # ROS can pass one threshold per model class. Offline calls keep the scalar default.
    cutoffs=np.asarray(conf,dtype=scores.dtype)
    if cutoffs.ndim:
        if cutoffs.shape!=(len(NAMES),):raise ValueError("Expected one threshold per class")
        cutoffs=cutoffs[cls]
    ids=np.flatnonzero(scores>=cutoffs)
    ids=ids[np.argsort(-scores[ids],kind='stable')]
    box=np.concatenate([p[:,:2]-.5*p[:,2:4],p[:,:2]+.5*p[:,2:4]],axis=1)
    keep=[]
    while ids.size and len(keep)<500:
        i,ids=ids[0],ids[1:]
        keep.append(i)
        ids=ids[(cls[ids]!=cls[i])|(overlap(box[i],box[ids])<=iou)]
    out=(box[keep]-np.array([x,y,x,y],dtype=np.float32))/r
    out=np.clip(out,0,[w,h,w,h])
    return np.column_stack([out,scores[keep],cls[keep]]),p[keep,6:]
def detect(engine,frame,conf=.5,masks=False):
    arr,meta=inputs(frame)
    pred,proto=engine(arr)
    if proto.shape!=SHAPES['proto'] or not np.isfinite(proto).all():raise ValueError('Nonfinite mask prototypes')
    rows,coeff=decode(pred,meta,frame.shape,conf)
    masks_out=[]
    if masks and len(rows):
        _,x,y,a,b=meta
        h,w=frame.shape[:2]
        logits=(coeff@proto[0].reshape(32,-1)).reshape(-1,160,160)
        for row,logit in zip(rows,logits):
            x1,y1,x2,y2=np.rint(row[:4]).astype(int)
            # Interpolate logits before thresholding, then crop to each detection.
            cut=cv2.resize(logit,(640,640))[y:y+b,x:x+a]
            crop=cv2.resize(cut,(w,h))[y1:y2,x1:x2]
            masks_out.append((crop>0).copy())
    return rows,masks_out
def draw(im,rows,masks):
    im=im.copy()
    line=max(1,round(max(im.shape[:2])/750))
    for i,row in enumerate(rows):
        x,y,u,v=np.rint(row[:4]).astype(int)
        sick=int(row[5])==0
        color=(48,45,255) if sick else (65,215,90)
        if masks:
            patch=im[y:v,x:u]
            sel=masks[i]
            patch[sel]=patch[sel]*.58+np.array(color)*.42
        cv2.rectangle(im,(x,y),(u,v),color,line+int(sick))
        if sick:cv2.putText(im,'FHB %.2f'%row[4],(x,max(y-4,16)),cv2.FONT_HERSHEY_SIMPLEX,.46*line,color,line,cv2.LINE_AA)
    n=int((rows[:,5]==0).sum())
    cv2.rectangle(im,(0,0),(280,31),(22,30,34),-1)
    cv2.putText(im,'scab %d   spike %d'%(n,len(rows)-n),(7,22),cv2.FONT_HERSHEY_SIMPLEX,.63,(255,255,255),1,cv2.LINE_AA)
    return im
def objects(rows):
    return [dict(label=NAMES[int(c)],class_id=int(c),score=round(float(s),5),xyxy=[round(float(t),2) for t in (x,y,u,v)]) for x,y,u,v,s,c in rows]
if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument('image')
    p.add_argument('output')
    p.add_argument('--cpu',action='store_true')
    p.add_argument('--conf',type=float,default=.5)
    p.add_argument('--masks',action='store_true')
    a=p.parse_args()
    im=cv2.imread(a.image)
    if im is None or Path(a.output).exists() or not 0<a.conf<1:p.error('Invalid input, threshold or output already exists')
    rows,masks=detect(CPU() if a.cpu else TRT(),im,a.conf,a.masks)
    if not cv2.imwrite(a.output,draw(im,rows,masks)):raise OSError(a.output)
    print(json.dumps(objects(rows)))
