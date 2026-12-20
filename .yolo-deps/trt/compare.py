import os, time, statistics, subprocess as sp, signal, sys, pathlib
import rospy, rosgraph
from sensor_msgs.msg import Image
from vision_msgs.msg import Detection2DArray
from gemini335_camera.srv import DetectImage
from contextlib import contextmanager
ws=pathlib.Path('/home/nvidia/yolo_ws')
logs=ws/'.yolo-deps/trt'
@contextmanager
def command(name,args):
    with open(logs/(name+'.log'),'w') as f:
        p=sp.Popen(args,stdout=f,stderr=sp.STDOUT,start_new_session=True)
        try: yield p
        finally:
            if p.poll() is None:
                p.send_signal(signal.SIGINT)
                try: p.wait(timeout=20)
                except sp.TimeoutExpired:
                    os.killpg(p.pid,signal.SIGTERM)
                    p.wait(timeout=10)
            f.flush()
            for line in (logs/(name+'.log')).read_text(errors='ignore').splitlines():
                if any(k in line for k in ['[ERROR]','[FATAL]','GPU inference:', 'YOLO model', 'exception','failed to load']): print(line[:250])
def wait_for(condition,timeout):
    start=time.monotonic()
    while not condition():
        if time.monotonic()-start>timeout: raise TimeoutError(str(condition))
        time.sleep(.004)
def run():
    wait_for(rosgraph.is_master_online,18)
    rospy.init_node('check_acceleration',anonymous=True,disable_rosout=True)
    rospy.wait_for_service('/yolos_detector/detect',timeout=28)
    names=rospy.get_param('/yolos_detector/class_names',[])
    print('labels',len(names),'gpu',rospy.get_param('/yolos_detector/use_gpu'))
    assert len(names)==29 and rospy.get_param('/yolos_detector/use_gpu')
    frames=[]
    def rec(msg):
        frames.append((time.monotonic(),msg.header.stamp.to_nsec(),len(msg.detections),(rospy.Time.now()-msg.header.stamp).to_sec()*1000))
    sub=rospy.Subscriber('/yolos_detector/detections',Detection2DArray,rec,queue_size=2)
    im=rospy.wait_for_message('/yolos_detector/image_annotated',Image,timeout=20)
    print('annotated',im.width,im.height,im.encoding,len(im.data))
    assert im.width*im.height*3==len(im.data)>0
    time.sleep(2)
    t=time.monotonic()
    loads=[]
    while time.monotonic()-t<12:
        loads.append(int(pathlib.Path('/sys/devices/gpu.0/load').read_text())/10)
        time.sleep(.07)
    end=time.monotonic()
    sample=[r for r in frames if t<=r[0]<end]
    print('Live frames',len(sample),'unique',len(set(x[1] for x in sample)),'fps',round(len(sample)/(end-t),2),'boxes',sum(r[2] for r in sample))
    ages=sorted(x[3] for x in sample)
    print('age median/p95 (ms)',round(statistics.median(ages),2),round(ages[int(.95*len(ages))],2),'GPU load mean/peak (%)',round(statistics.mean(loads),2),max(loads))
    resp=rospy.ServiceProxy('/yolos_detector/detect',DetectImage)()
    print('service',resp.success,resp.message)
    assert resp.success and len(sample)>5
    sub.unregister()
    # Collect frames in RAM only for identical inputs to both backends.
    samples=[]
    def collect(m):
        if len(samples)<20 and (not samples or (m.header.stamp-samples[-1].header.stamp).to_sec()>.14):
            samples.append(m)
    sub=rospy.Subscriber('/camera/color/image_raw',Image,collect,queue_size=1,buff_size=8388608)
    wait_for(lambda: len(samples)>=20,10)
    sub.unregister()
    return samples
def replay(samples, gpu):
    name='check_trt' if gpu else 'check_cpu'
    exe='yolos_detector_trt_node' if gpu else 'yolos_detector_node'
    pub=rospy.Publisher('/bench/rgb',Image,queue_size=1)
    outputs={}
    def receive(m):
        outputs[m.header.stamp.to_nsec()]=(time.monotonic(),m.detections)
    sub=rospy.Subscriber('/'+name+'/detections',Detection2DArray,receive,queue_size=1)
    times=[]
    out=[]
    with command(name,[str(ws/'devel/lib/gemini335_camera'/exe),'__name:='+name,'image_raw:=/bench/rgb','_use_gpu:='+str(gpu).lower(),'_box_smoothing_enabled:=false','_conf_threshold:=0.45','_nms_threshold:=0.45','_model_path:='+str(ws/'weights/plantdoc-yolo11n.onnx')]) as p:
        wait_for(lambda: pub.get_num_connections()>0 and sub.get_num_connections()>0,25)
        time.sleep(.25)
        for i,m in enumerate(samples):
            key=m.header.stamp.to_nsec()
            t=time.monotonic()
            pub.publish(m)
            wait_for(lambda: key in outputs,5)
            a,d=outputs[key]
            if i>=3: times.append((a-t)*1000)
            out.append(d)
        print(name, 'round_trip_ms',round(statistics.median(times),2),'boxes',sum(map(len,out)))
    sub.unregister()
    pub.unregister()
    return out
def iou(a,b):
    def overlap(a0,w0,b0,w1): return max(0,min(a0+w0/2,b0+w1/2)-max(a0-w0/2,b0-w1/2))
    area=overlap(a.center.x,a.size_x,b.center.x,b.size_x)*overlap(a.center.y,a.size_y,b.center.y,b.size_y)
    return area/(a.size_x*a.size_y+b.size_x*b.size_y-area)
def compare(cpu,gpu):
    scores=[]; ious=[]
    for ds,gs in zip(cpu,gpu):
        rest=list(gs)
        for d in ds:
            candidates=[(iou(d.bbox,g.bbox),i) for i,g in enumerate(rest) if g.results[0].id==d.results[0].id]
            if not candidates: continue
            score,i=max(candidates)
            if score>=.5:
                g=rest.pop(i)
                scores.append(abs(d.results[0].score-g.results[0].score))
                ious.append(score)
    print('same frames',len(cpu),'matched IoU>=0.5',len(ious),'median IoU',statistics.median(ious) if ious else None,'max confidence difference',max(scores) if scores else None)
if rosgraph.is_master_online(): raise RuntimeError("This test needs a private ROS master")
with command('bench-master',['roscore','-p','11435']):
    wait_for(rosgraph.is_master_online,15)
    with command('gpu-live',['bash',str(ws/'.yolo-deps/run-gpu.sh'),'-p','11435']):
        samples=run()
    time.sleep(1)
    compare(replay(samples,False),replay(samples,True))
    rospy.signal_shutdown('Done')

