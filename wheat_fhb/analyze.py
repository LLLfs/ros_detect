from pathlib import Path
import argparse,datetime,hashlib,json,sys,os,csv
from types import SimpleNamespace as Obj
import numpy as np
import cv2,torch
from openpyxl import Workbook
from openpyxl.writer.excel import ExcelWriter
import zipfile
class XlsxZip(zipfile.ZipFile):
    def writestr(self, name, data, *args, **kw):
        if isinstance(name,str) and datetime.datetime.now().year<1980:
            name=zipfile.ZipInfo(name)
            name.compress_type=self.compression
        return super().writestr(name,data,*args,**kw)
def write_xlsx(wb,path):
    with XlsxZip(path,'w',zipfile.ZIP_DEFLATED,strict_timestamps=False) as archive:
        ExcelWriter(wb,archive).save()
import joblib.numpy_pickle as jp
from sklearn.preprocessing import StandardScaler
from wfd import TRT,inputs,decode,draw,objects,NAMES
from traits import red_tags_extracted,trait_output_red_tags,trait_output_without_red_tags,predict_disease_label,Coordinate_filtering
ROOT=Path(__file__).resolve().parent
SOURCE=ROOT/'Wheat_FHB_analytic_platform-1.15'
class Reader(jp.NumpyUnpickler):
    def find_class(self,mod,name):
        if (mod,name) not in {('numpy','dtype'),('numpy','ndarray'),('numpy.core.multiarray','scalar'),('joblib.numpy_pickle','NumpyArrayWrapper'),('sklearn.preprocessing._data','StandardScaler')}:
            raise ValueError((mod,name))
        return super().find_class(mod,name)
def load_classifier():
    p=SOURCE/'Trained_deep_learning_models/Resistance classfication model.joblib'
    assert hashlib.sha256(p.read_bytes()).hexdigest()=='fe7ab814f1bce6c02baa7b0667a4fb2199539ff33c8a261ef7b6f0cd474a9f24'
    with p.open('rb') as f:m=Reader(str(p),f).load()
    assert m['X_scaled'].shape[1]==2 and len(m['clusters'])==len(m['X_scaled'])
    return m
def infer(net, im):
    # Reproduce upstream process_mask and masks2segments in network coordinates.
    x,meta=inputs(im)
    pred,proto=net(x)
    rows,coeff=decode(pred,meta,im.shape,.5,.7)
    masks=[]; polygons=[]
    ratio,left,top,_,_=meta
    h,w=im.shape[:2]
    logits=coeff@proto[0].reshape(32,-1)
    for row,z in zip(rows,logits):
        x1,y1,x2,y2=np.rint(row[:4]).astype(int)
        logits2d=z.reshape(160,160)
        prob=1/(1+np.exp(-np.clip(logits2d,-80,80)))
        a,b,c,d=np.ceil((row[:4]*ratio+[left,top,left,top])/4).astype(int).clip(0,160)
        crop=np.zeros_like(prob)
        crop[b:d,a:c]=prob[b:d,a:c]
        mask=(cv2.resize(crop,(640,640),interpolation=cv2.INTER_LINEAR)>.5).astype(np.uint8)
        contours=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[-2]
        poly=max(contours,key=len).reshape(-1,2).astype(np.float32) if contours else np.empty((0,2),np.float32)
        poly-=np.array([(640-w*ratio)/2,(640-h*ratio)/2])
        poly/=ratio
        poly=np.clip(poly,0,[w,h])
        polygons.append(poly)
        region=np.zeros((y2-y1,x2-x1),np.uint8)
        if len(poly)>=3 and region.size:cv2.fillPoly(region,[np.rint(poly-[x1,y1]).astype(np.int32)],1)
        masks.append(region.astype(bool))
    return rows,masks,polygons
class Boxes(list):pass
class Masks(list):pass
class Predictions:
    def __init__(self,rows,masks,polygons):
        boxes=Boxes()
        boxes.xyxy=torch.from_numpy(rows[:,:4])
        boxes.cls=torch.from_numpy(rows[:,5])
        shapes=Masks()
        shapes.xy=[]
        for i,(row,mask) in enumerate(zip(rows,masks)):
            boxes.append(Obj(cls=boxes.cls[i:i+1],xyxy=boxes.xyxy[i:i+1]))
            shapes.append(mask)
            shapes.xy.append(polygons[i])
        self.result=[Obj(boxes=boxes,masks=shapes,names=dict(enumerate(NAMES)))]
    def predict(self,*args,**kwargs):return self.result
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('source',nargs='?',type=Path,default=SOURCE/'Testing_data')
    ap.add_argument('--out',type=Path,default=ROOT/'results'/datetime.datetime.now().strftime('%Y%m%d-%H%M%S-%f'))
    ap.add_argument('--mode',choices=['both','tags','plot'],default='both')
    args=ap.parse_args()
    files=sorted(f for f in args.source.iterdir() if f.suffix.lower() in {'.png','.jpg','.jpeg','.bmp','.tif','.tiff'}) if args.source.is_dir() else [args.source]
    if not files:ap.error('no input images')
    args.out.mkdir(exist_ok=False,parents=True)
    cv2.setNumThreads(1)
    classifier=load_classifier()
    net=TRT()
    modes=['tags','plot'] if args.mode=='both' else [args.mode]
    tab={m:[] for m in modes}
    for i,p in enumerate(files):
        im=cv2.imread(str(p))
        if im is None:raise ValueError(str(p))
        dest=args.out/('%03d'%i)
        dest.mkdir()
        rows,ms,polys=infer(net,im)
        obj=Predictions(rows,ms,polys)
        tags,tag_im=red_tags_extracted(str(p))
        assert cv2.imwrite(str(dest/'tags.jpg'),tag_im)
        assert cv2.imwrite(str(dest/'detections.jpg'),draw(im,rows,ms))
        (dest/'objects.json').write_text(json.dumps(dict(file=p.name,tags=tags,objects=objects(rows),polygons=[a.tolist() for a in obj.result[0].masks.xy]),default=int))
        for mode in modes:
            feats=[None]*5
            grade='N/A'
            state='ok'
            if not len(rows):state='no detected ears'
            elif mode=='tags' and (not tags or len(rows)<4):state='no tags or fewer than 4 ears'
            else:
                if mode=='tags':feats=list(trait_output_red_tags(str(p),obj)[1:6])
                else:feats=list(trait_output_without_red_tags(str(p),obj)[:5])
                feats=list(map(float,feats))
                if not np.isfinite(feats).all():raise ValueError('invalid features')
                grade=str(predict_disease_label(feats[1],feats[3],classifier))
            tab[mode].append([p.name,*feats,grade,len(rows),int((rows[:,5]==0).sum()),len(tags),state,dest.name])
            print(mode,p.name,len(rows),int((rows[:,5]==0).sum()),grade,state,flush=True)
    for mode in modes:
        tag=mode=='tags'
        stem='Results_'+('with' if tag else 'without')+'_red_tags'
        region='ROI' if tag else 'Plot'
        header=['Image name','SxSpkPct_ROI' if tag else 'SxSpkratio_Plot','CumSxArea_'+region,'AvgSxArea_Spk','CumSxLen_'+region,'AvgSxLen_Spk','Resistance level','Total','Scab','Red tags','Status','Folder']
        wb=Workbook()
        for line in [header]+tab[mode]:
            wb.active.append(line)
            wb.active.cell(wb.active.max_row,1).data_type='s'
        write_xlsx(wb,args.out/(stem+'.xlsx'))
        with (args.out/(stem+'.csv')).open('w',encoding='utf-8-sig',newline='') as f:csv.writer(f).writerows([header]+tab[mode])
    print('Results',args.out)
if __name__=='__main__':main()
