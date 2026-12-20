import os, sys, time, signal, subprocess, queue, json
from pathlib import Path
import cv2,rospy,rosgraph
from sensor_msgs.msg import Image
from vision_msgs.msg import Detection2DArray
from gemini335_camera.srv import DetectImage
import statistics
ws=Path('/home/nvidia/yolo_ws')
out=Path(__file__).resolve().parent/'logs'
live='--live' in sys.argv
mode='camera' if live else 'replay'
if rosgraph.is_master_online(): raise RuntimeError('Refusing to share a ROS master')
start=[str(ws/'run-tomato.sh')]
if not live: start+=['start_camera:=false']
log=out/(mode+'.log')
def until(fn,sec):
    end=time.monotonic()+sec
    while not fn():
        if time.monotonic()>end or proc.poll()!=None: raise RuntimeError('Timeout or stopped node')
        time.sleep(.04)
def check():
    until(rosgraph.is_master_online,20)
    rospy.init_node('tomato_test',anonymous=True,disable_rosout=True,disable_signals=True)
    rospy.wait_for_service('/yolos_detector/detect',timeout=40)
    names=rospy.get_param('/yolos_detector/class_names')
    assert names==(ws/'weights/tomato-uav/best.names').read_text().splitlines()
    assert rospy.get_param('/yolos_detector/use_gpu') is True
    assert rospy.get_param('/yolos_detector/conf_threshold')==0.55
    print('classes',names,flush=True)
    q=queue.Queue()
    sub=rospy.Subscriber('/yolos_detector/detections',Detection2DArray,q.put,queue_size=4,tcp_nodelay=True)
    service=rospy.ServiceProxy('/yolos_detector/detect',DetectImage)
    if live:
        image_times=[]
        annsub=rospy.Subscriber('/yolos_detector/image_annotated',Image,lambda m:image_times.append(m.header.stamp.to_nsec()),queue_size=1,buff_size=16000000)
        frame=rospy.wait_for_message('/yolos_detector/image_annotated',Image,timeout=25)
        print('Live annotated',frame.width,frame.height,frame.encoding,flush=True)
        assert frame.width*frame.height*3==len(frame.data)>0
        time.sleep(2)
        while not q.empty(): q.get_nowait()
        image_times.clear()
        stamps=[]
        t=time.monotonic()
        while time.monotonic()-t<8:
            stamps.append(q.get(timeout=5).header.stamp.to_nsec())
        elapsed=time.monotonic()-t
        report=dict(unique=len(set(stamps)),fps=len(set(stamps))/elapsed,annotated_fps=len(set(image_times))/elapsed,width=frame.width,height=frame.height,service=service().success)
        assert len(set(stamps))>5 and report['service']
        print(report)
        (out/'camera.json').write_text(json.dumps(report))
        return
    pub=rospy.Publisher('/camera/color/image_raw',Image,queue_size=1)
    ann=queue.Queue()
    sub2=rospy.Subscriber('/yolos_detector/image_annotated',Image,ann.put,queue_size=1,buff_size=16000000)
    until(lambda:pub.get_num_connections() and sub.get_num_connections() and sub2.get_num_connections(),10)
    def send(f):
        img=cv2.imread(str(f))
        msg=Image()
        msg.header.stamp=rospy.Time.now()
        msg.header.frame_id=f.stem
        msg.height,msg.width=img.shape[:2];msg.step=msg.width*3;msg.encoding='bgr8';msg.data=img.tobytes()
        t=time.monotonic()
        pub.publish(msg)
        resp=q.get(timeout=10)
        dur=(time.monotonic()-t)*1e3
        assert resp.header.stamp==msg.header.stamp
        dets=[]
        for d in resp.detections:
            b=d.bbox
            dets.append([d.results[0].id,d.results[0].score,[b.center.x-b.size_x/2,b.center.y-b.size_y/2,b.center.x+b.size_x/2,b.center.y+b.size_y/2]])
        return sorted(dets,key=lambda a:-a[1]),dur
    data=Path('/home/nvidia/tomato_uav/v5_trt85/Jetson_Test')
    sample=data/'quick/images/3_caterpillar_01.jpg'
    result,_=send(sample)
    print('caterpillar',result,flush=True)
    im=ann.get(timeout=8)
    assert im.width*im.height*3==len(im.data)>0
    sub2.unregister()
    assert result and result[0][0]==3
    s=service();assert s.success and len(s.detections.detections)>0
    q.get(timeout=5)
    ref=json.loads((data/'full/gpu/boxes.json').read_text())
    rows={}; tp=fp=fn=0; diff=[]
    for f in sorted((data/'full/images').glob('*.jpg')):
        dets,dur=send(f)
        gt=ref[f.name]['gt'];used=set()
        for c,sc,(a,b,u,v) in dets:
            scores=[]
            for i,(k,(x,y,r,t)) in enumerate(gt):
                if k!=c or i in used:continue
                area=max(0,min(u,r)-max(a,x))*max(0,min(v,t)-max(b,y))
                scores.append((area/((u-a)*(v-b)+(r-x)*(t-y)-area),i))
            ov,i=max(scores,default=(0,-1))
            if ov>=.5:used.add(i)
        tp+=len(used);fp+=len(dets)-len(used);fn+=len(gt)-len(used)
        if sorted(d[0] for d in dets)!=sorted(d[0] for d in ref[f.name]['pred']): diff.append(f.name)
        rows[f.name]=dict(pred=dets,ms=dur)
    assert len(rows)==624
    stats=dict(images=len(rows),tp=tp,fp=fp,fn=fn,precision=tp/max(1,tp+fp),recall=tp/(tp+fn),changed_counts=len(diff),median_ms=statistics.median(a['ms'] for a in rows.values()))
    print(stats,'differences',diff[:10])
    (out/'replay.json').write_text(json.dumps(dict(summary=stats,changes=diff,frames=rows)))
with log.open('w') as file:
    proc=subprocess.Popen(start,stdout=file,stderr=subprocess.STDOUT,start_new_session=True)
    try:check()
    finally:
        if proc.poll() is None:
            proc.send_signal(signal.SIGINT)
            try:proc.wait(timeout=25)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid,signal.SIGTERM);proc.wait(10)
        file.flush()
        for l in log.read_text(errors='replace').splitlines():
            if any(x in l for x in ('GPU inference:', 'YOLO model ', 'ERROR','FATAL','Exception','failed to','TensorRT:')):print(l[:300])
