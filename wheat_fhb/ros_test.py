import os,signal,subprocess,time,queue,rospy,rosgraph,cv2,json
from pathlib import Path
from sensor_msgs.msg import Image
from std_msgs.msg import String
assert os.environ['ROS_MASTER_URI']=='http://127.0.0.1:11542' and not rosgraph.is_master_online()
children=[]
def start(cmd):
    children.append(subprocess.Popen(cmd,start_new_session=True,stdout=open(cmd[0].split('/')[-1]+'.log','w'),stderr=subprocess.STDOUT))
def wait(check):
    end=time.monotonic()+50
    while not check():
        assert time.monotonic()<end and all(c.poll() is None for c in children)
        time.sleep(.2)
try:
    start(['roscore','-p','11542'])
    wait(rosgraph.is_master_online)
    rospy.init_node('wfd_verify',anonymous=True,disable_signals=True)
    start(['./run.sh','node','_image:=/wfd_replay/image','_masks:=true'])
    q=queue.Queue();a=queue.Queue()
    pub=rospy.Publisher('/wfd_replay/image',Image,queue_size=1)
    sub=rospy.Subscriber('/ofhb/detections',String,lambda m:q.put(json.loads(m.data)))
    view=rospy.Subscriber('/ofhb/image_annotated',Image,lambda m:a.put((m.header.stamp.to_nsec(),m.width,m.height)),buff_size=32000000,queue_size=1)
    wait(lambda:all(x.get_num_connections()>0 for x in [pub,sub,view]))
    time.sleep(.5)
    records=[]
    for p in sorted(Path('Wheat_FHB_analytic_platform-1.15/Testing_data').glob('*.jpg')):
        im=cv2.imread(str(p));m=Image();m.height,m.width=im.shape[:2]
        m.step=m.width*3;m.encoding='bgr8';m.data=im.tobytes()
        m.header.frame_id=p.name;m.header.stamp=rospy.Time.now()
        pub.publish(m)
        row=q.get(timeout=15);img=a.get(timeout=15)
        assert row['stamp_ns']==m.header.stamp.to_nsec() and img==(row['stamp_ns'],m.width,m.height)
        records.append([p.name,row['scab'],row['spike']])
    print(records)
    Path('results/official/ros.json').write_text(json.dumps(records))
finally:
    for p in reversed(children):
        if p.poll() is None:os.killpg(p.pid,signal.SIGINT)
        try:p.wait(timeout=12)
        except subprocess.TimeoutExpired:os.killpg(p.pid,signal.SIGTERM)
