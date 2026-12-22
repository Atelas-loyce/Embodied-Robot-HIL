source /opt/ros/jazzy/setup.bash && export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp ROS_DOMAIN_ID=93 ROS_LOCALHOST_ONLY=1 && export LEKIWI_NO_RVIZ=1 LEKIWI_PORT=15943; log=$(mktemp); bash start_explore.sh >"$log" 2>&1 & runner=$!; trap "kill -TERM $runner 2>/dev/null || true" EXIT; sleep 5; python3 - << "PY"
import socket,json,time,math,numpy as np
sock=socket.create_connection(("127.0.0.1",15943),timeout=3)
sock.setblocking(False)
x=y=yaw=v=w=0.
buf=b""
a=np.arange(360)*np.pi/180-np.pi
start=time.monotonic()
while time.monotonic()-start<28:
    try:
        buf+=sock.recv(65536)
        while b"\n" in buf:
            line,buf=buf.split(b"\n",1)
            cmd=json.loads(line)
            v,w=cmd["vx"],cmd["wz"]
    except BlockingIOError: pass
    yaw+=w*.05
    x+=v*.05*math.cos(yaw)
    y+=v*.05*math.sin(yaw)
    if abs(yaw)>5.9 and math.hypot(x,y)>.12:
        print("PASS motion",x,y,yaw)
        break
    dx,dy=np.cos(a+yaw),np.sin(a+yaw)
    with np.errstate(divide="ignore"):
        scan=np.minimum(np.where(dx>0,(3-x)/dx,(-2-x)/dx),np.where(dy>0,(2-y)/dy,(-2-y)/dy))
    pkt=dict(state="EXPLORE",pos=[x,y,0.],quat=[0.,0.,math.sin(yaw/2),math.cos(yaw/2)],vel=[v,0.,w],ranges=scan.tolist(),memory=dict(cubes=[],zone=None))
    sock.sendall((json.dumps(pkt)+"\n").encode())
    time.sleep(.05)
print("end",x,y,yaw)
assert math.hypot(x,y)>.12
PY
status=$?
kill -TERM "$runner"; wait "$runner"; trap - EXIT; grep -E "ERROR|lekiwi_frontier|Traceback|Exception|Failed|Error:|Activating collision|Spin completed" "$log" | tail -25; echo "$log"
exit "$status"
