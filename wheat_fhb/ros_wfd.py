"""Standalone ROS Noetic node. Run alongside the Gemini 335 camera."""
import os
from pathlib import Path
import yaml
from wfd import NAMES
import threading
import json
from wfd import TRT,detect,draw,objects,np,cv2
def frame_of(msg):
    if msg.encoding not in ('rgb8','bgr8'):raise ValueError('Expected rgb8/bgr8')
    b=np.ndarray((msg.height,msg.width,3),dtype=np.uint8,buffer=msg.data,strides=(msg.step,3,1))
    return cv2.cvtColor(b,cv2.COLOR_RGB2BGR) if msg.encoding=='rgb8' else b
def class_thresholds(rospy,default):
    config=Path(__file__).with_name('class_conf.yaml')
    base=yaml.safe_load(config.read_text())
    if base is None:base={}
    extra=rospy.get_param('~class_conf_thresholds',{})
    if not isinstance(base,dict) or not isinstance(extra,dict):
        raise ValueError("class_conf_thresholds must be a mapping")
    values={**base,**extra}
    for key in NAMES:
        if rospy.has_param('~conf_'+key):
            values[key]=rospy.get_param('~conf_'+key)
    for name,value in values.items():
        if name not in NAMES or type(value) not in (int,float) or not 0<=value<=1:
            raise ValueError("Invalid class threshold %s=%r (expected scab/spike in [0,1])"%(name,value))
    result=[values.get(name,default) for name in NAMES]
    rospy.loginfo('WFD confidence: %s',dict(zip(NAMES,result)))
    return result

def main():
    import rospy
    from sensor_msgs.msg import Image
    from std_msgs.msg import String
    cv2.setNumThreads(1)
    rospy.init_node('ofhb_wfd',anonymous=True)
    image_topic=rospy.get_param('~image','/camera/color/image_raw')
    preview=rospy.get_param('~preview','/ofhb/image_annotated')
    masks=rospy.get_param('~masks',False)
    conf=float(rospy.get_param('~conf',.5))
    if not (0<conf<1):raise ValueError('Invalid confidence')
    if image_topic==preview:raise ValueError('Input and output must differ')
    conf=class_thresholds(rospy,conf)
    backend=TRT()
    pub=rospy.Publisher(preview,Image,queue_size=1)
    hits=rospy.Publisher('/ofhb/detections',String,queue_size=1)
    lock=threading.Condition()
    latest=[None]
    def accept(m):
        with lock:
            latest[0]=m
            lock.notify()
    sub=rospy.Subscriber(image_topic,Image,accept,queue_size=1,buff_size=16777216,tcp_nodelay=True)
    rospy.loginfo('WFD active: %s -> %s, /ofhb/detections',image_topic,preview)
    while not rospy.is_shutdown():
        with lock:
            if latest[0] is None: lock.wait(.5)
            msg,latest[0]=latest[0],None
        if msg is None:
            rospy.logwarn_throttle(10,'Waiting for '+image_topic)
            continue
        try:frame=frame_of(msg)
        except (TypeError,ValueError) as e:
            rospy.logwarn_throttle(10,str(e))
            continue
        show=pub.get_num_connections()>0
        rows,mat=detect(backend,frame,conf,show and masks)
        n=int((rows[:,5]==0).sum())
        hits.publish(String(data=json.dumps(dict(stamp_ns=msg.header.stamp.to_nsec(),frame_id=msg.header.frame_id,
                     width=msg.width,height=msg.height,scab=n,spike=len(rows)-n,objects=objects(rows)))))
        if show:
            result=Image()
            result.header=msg.header
            result.height,result.width=frame.shape[:2]
            result.step=result.width*3
            result.encoding='bgr8'
            result.is_bigendian=False
            result.data=draw(frame,rows,mat).tobytes()
            pub.publish(result)
if __name__=='__main__':main()
