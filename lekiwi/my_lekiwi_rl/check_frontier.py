"""Isolated ROS graph test, no real Nav2 or simulator. Run only in domain 93."""
import os
import time
import numpy as np
from frontier_grid import choose
from ros2_frontier_explorer import Explorer, Spin, NavigateToPose, OccupancyGrid, String, rclpy
from geometry_msgs.msg import TransformStamped
from rclpy.action import ActionServer, CancelResponse
from rclpy.executors import MultiThreadedExecutor
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.qos import QoSProfile, DurabilityPolicy
from tf2_ros import TransformBroadcaster


def test():
    assert os.environ.get('ROS_DOMAIN_ID') == '93'
    grid = np.full((80,100),-1,dtype=np.int8)
    grid[10:70,10:90] = 0
    grid[:,60] = 100
    xy = (1.5,2.)
    def pick(scans, blocked):
        return choose(grid,.05,(0,0,0),xy,scans,blocked)
    goal = pick([xy],[])
    assert goal[0]<2.71 and goal[2]=='frontier'
    other = pick([xy],[goal[:2]])
    assert np.linalg.norm(np.subtract(goal[:2],other[:2]))>.55
    grid[grid<0]=100
    assert pick([xy],[])[2]=='survey'
    assert pick([xy],[(1.5,2.)]*2)[0]<2.71
    grid[:]=100
    assert pick([xy],[]) is None
    grid[10:70,10:90]=0
    grid[:,90:]=-1
    rclpy.init()
    n=Explorer()
    sim=rclpy.create_node("exploration_test")
    ex=MultiThreadedExecutor(num_threads=4)
    ex.add_node(n)
    ex.add_node(sim)
    mp=sim.create_publisher(OccupancyGrid,'map',QoSProfile(depth=1,durability=DurabilityPolicy.TRANSIENT_LOCAL))
    sp=sim.create_publisher(String,'lekiwi_state',10)
    tf=TransformBroadcaster(sim)
    m=OccupancyGrid()
    m.header.frame_id='map'
    m.info.resolution=.05
    m.info.width,m.info.height=100,80
    m.info.origin.orientation.w=1.
    m.data=grid.flatten().tolist()
    t=TransformStamped()
    t.header.frame_id='map'
    t.child_frame_id='base_footprint'
    t.transform.translation.x,t.transform.translation.y=xy
    t.transform.rotation.w=1.
    events=[]
    def scan(h):
        events.append('scan')
        h.succeed()
        return Spin.Result()
    def nav(h):
        assert h.request.pose.header.frame_id=='map'
        if 'fail' not in events:
            events.append('fail')
            h.abort()
        else:
            events.append('move')
            for _ in range(80):
                if h.is_cancel_requested:
                    h.canceled()
                    events.append('cancel')
                    break
                time.sleep(.05)
            else:
                h.abort()
        return NavigateToPose.Result()
    a=ActionServer(sim,Spin,'spin',scan)
    b=ActionServer(sim,NavigateToPose,'navigate_to_pose',nav,
                   callback_group=ReentrantCallbackGroup(),cancel_callback=lambda _: CancelResponse.ACCEPT)
    def send():
        t.header.stamp=sim.get_clock().now().to_msg()
        tf.sendTransform(t)
        mp.publish(m)
        sp.publish(String(data='PAUSED' if 'move' in events else 'EXPLORE'))
    sim.create_timer(.1,send)
    end=time.monotonic()+15
    try:
        while time.monotonic()<end and ('cancel' not in events or n.active is not None):
            ex.spin_once(timeout_sec=.1)
        assert events==['scan','fail','move','cancel'],events
        assert n.blocked and n.active is None
        for _ in range(12):
            ex.spin_once(timeout_sec=.02)
        print('PASS',events)
    finally:
        ex.shutdown()
        a.destroy()
        b.destroy()
        sim.destroy_node()
        n.destroy_node()
        rclpy.shutdown()


if __name__=='__main__':
    test()

