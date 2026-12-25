"""Compare the deployed engine to the exported detector on the same sample frames."""
import argparse,sys,time
from wfd import *
def run(backend,dest):
    dest.mkdir(exist_ok=True)
    ref=json.loads((HERE/'reference.json').read_text())
    logs=[]
    for name,val in ref.items():
        frame=cv2.imread(str(HERE/'samples'/name))
        if frame is None:raise ValueError(name)
        st=time.perf_counter()
        rows,masks=detect(backend,frame,.5,True)
        elapsed=time.perf_counter()-st
        baseline=np.array(val['pred'])
        total=sum(int(mat.sum()) for mat in masks)
        ratio=total/max(1,sum(val['mask_pixels']))
        detail={'frame':name,'mask_area_ratio':ratio,'pass':bool(.80<ratio<1.2),'time_with_masks_ms':round(elapsed*1e3,1)}
        for c,key in enumerate(NAMES):
            a=baseline[baseline[:,5]==c,:4]
            b=rows[rows[:,5]==c,:4]
            used=set()
            for box in b:
                if not len(a):continue
                iou=overlap(box,a)
                if used:iou[list(used)]=0
                if iou.max()>=.8:used.add(int(iou.argmax()))
            detail[key]=dict(reference=len(a),actual=len(b),matched=len(used))
            if c==0:
                ok=len(used)>=max(int(len(a)>0),len(a)-1) and len(b)-len(used)<=1
            else:ok=len(used)>=.90*max(len(a),len(b))
            detail['pass'] &= bool(ok)
        print(detail,flush=True)
        logs.append(detail)
        if not cv2.imwrite(str(dest/name),draw(frame,rows,masks)):raise IOError(name)
        (dest/(name+'.json')).write_text(json.dumps(objects(rows)))
    report=dict(passed=all(v['pass'] for v in logs),results=logs)
    (dest/'check.json').write_text(json.dumps(report,indent=2))
    if not report['passed']:raise RuntimeError('Engine output differs from reference')
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--cpu',action='store_true')
    p.add_argument('--engine',type=Path)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    cv2.setNumThreads(1)
    run(CPU() if a.cpu else TRT(a.engine),a.out)
