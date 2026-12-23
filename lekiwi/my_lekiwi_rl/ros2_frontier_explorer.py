"""Run in ROS 2 Jazzy alongside the bridge, SLAM and Nav2."""
import json
import os
import math
import time
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.action import ActionClient
from rclpy.qos import QoSProfile, DurabilityPolicy, ReliabilityPolicy
from tf2_ros import Buffer, TransformListener, TransformException
from nav_msgs.msg import OccupancyGrid
from std_msgs.msg import String
from nav2_msgs.action import NavigateToPose, Spin
from action_msgs.msg import GoalStatus
from frontier_grid import choose
from patrol_shape import SWEEP_RADIUS


def yaw(q):
    return math.atan2(2*(q.w*q.z+q.x*q.y),1-2*(q.y*q.y+q.z*q.z))


class Explorer(Node):
    def __init__(self):
        super().__init__('lekiwi_frontier')
        self.tf = Buffer()
        self.listener = TransformListener(self.tf,self)
        self.nav = ActionClient(self,NavigateToPose,'navigate_to_pose')
        self.spin_client = ActionClient(self,Spin,'spin')
        self.grid = None
        self.mode = ''
        self.last_state = self.last_map = self.next_plan = 0.
        self.scanned, self.blocked = [], []
        self.active = self.goal_handle = self.goal = None
        self.cancelled = self.failed = False
        self.need_scan = True
        self.counts = None
        self.task = self.answer = None
        self.zone_odom = None
        self.rejected = []
        self.answer_pub = self.create_publisher(String,'/lekiwi_arrival',10)
        self.last_log = ''
        self.create_subscription(OccupancyGrid,'/map',self.map_cb,
            QoSProfile(depth=1,durability=DurabilityPolicy.TRANSIENT_LOCAL,
                       reliability=ReliabilityPolicy.RELIABLE))
        self.create_subscription(String,'/lekiwi_state',self.state_cb,10)
        self.create_subscription(String,'/lekiwi_memory',self.memory_cb,10)
        if os.getenv("LEKIWI_MEASURE"):
            from nav_msgs.msg import Path
            self.create_subscription(Path, "/plan", self.plan_sample, 10)
        self.timer = self.create_timer(.25,self.tick)

    def plan_sample(self, msg):
        print("PLAN", self.active, len(msg.poses), flush=True)

    def log(self, msg):
        if msg != self.last_log:
            self.get_logger().info(msg)
            self.last_log = msg

    def map_cb(self,msg):
        if msg.header.frame_id == 'map' and msg.info.resolution > 0 and len(msg.data):
            self.grid = msg
            self.last_map = time.monotonic()

    def state_cb(self,msg):
        self.mode, self.last_state = msg.data, time.monotonic()

    def memory_cb(self,msg):
        m = json.loads(msg.data) or {}
        task=m.get('task')
        self.zone_odom=(m.get('zone') or {}).get('xyz')
        if task != self.task:
            if task and (not self.task or task['session']!=self.task['session']):
                self.scanned.clear()
                self.blocked.clear()
                self.need_scan=True
            self.cancel()
            self.task,self.answer=task,None
            self.rejected.clear()
        counts = (len(m.get('cubes',[])), bool(m.get('zone')))
        if counts != self.counts:
            self.counts = counts
            self.get_logger().info(f'Memory: cubes={counts[0]}, zone={counts[1]}')

    def pose(self):
        try:
            t = self.tf.lookup_transform('map','base_footprint',rclpy.time.Time())
            if abs(self.get_clock().now().nanoseconds-rclpy.time.Time.from_msg(t.header.stamp).nanoseconds)>2e9:
                return None
            p = t.transform.translation
            return p.x,p.y
        except TransformException:
            return None

    def send(self, kind, xy, heading=0.):
        if kind == 'spin':
            client, msg = self.spin_client, Spin.Goal()
            msg.target_yaw = 2*math.pi
            msg.time_allowance.sec = 40
        else:
            client, msg = self.nav, NavigateToPose.Goal()
            msg.pose.header.frame_id = 'map'
            msg.pose.header.stamp = self.get_clock().now().to_msg()
            msg.pose.pose.position.x, msg.pose.pose.position.y = xy
            msg.pose.pose.orientation.w = math.cos(heading/2)
            msg.pose.pose.orientation.z = math.sin(heading/2)
        self.action_task = self.task
        self.active, self.goal = kind, xy
        self.cancelled = self.handoff = False
        self.deadline = time.monotonic() + (46 if kind=='spin' else 90)
        self.log(f'{kind}: ({xy[0]:.2f}, {xy[1]:.2f})')
        client.send_goal_async(msg).add_done_callback(self.accepted)

    def accepted(self,f):
        h = f.result()
        if not h.accepted:
            self.finish(False)
            return
        self.goal_handle = h
        h.get_result_async().add_done_callback(
            lambda result:self.finish(result.result().status==GoalStatus.STATUS_SUCCEEDED))
        if self.cancelled:
            h.cancel_goal_async()

    def cancel(self):
        if self.active and not self.cancelled:
            self.cancelled = True
            if self.goal_handle:
                return self.goal_handle.cancel_goal_async()

    def finish(self,ok):
        now = time.monotonic()
        kind, self.active, self.goal_handle = self.active, None, None
        self.next_plan = now+1.
        if self.action_task and self.action_task["phase"] in ("SCAN","GOTO"):
            if self.task == self.action_task and self.mode != "PAUSED":
                self.respond(bool(ok and not self.cancelled))
            self.failed = False
            return
        if getattr(self,'handoff',False) and self.task and self.task['phase']==kind:
            self.handoff=False
            self.respond(True)
            return
        if self.cancelled and not self.failed:
            self.need_scan = True
            return
        self.failed = False
        if kind in ('PICK','RETURN'):
            if self.task and self.task['phase']==kind:
                if ok and not self.cancelled:
                    self.respond(True)
                else:
                    self.rejected.append(self.goal)
            return
        if not ok or self.cancelled:
            if kind == "spin" and not self.scanned:
                self.next_plan = now+2.
            self.blocked.append((self.goal,now+75))
            self.log('Action failed; avoid this location for 75 s')
        elif kind=='spin':
            self.scanned.append(self.goal)
            self.log(f'Scans completed: {len(self.scanned)}')
        else:
            self.need_scan = True


    def collection(self,pos,grid,info,now):
        task=self.task
        if not task or task['phase']=='SEARCH':
            return False
        if task["phase"] == "SCAN" and self.answer is None:
            self.need_scan = True
            return False
        if task['phase'] not in ('PICK','RETURN','SCAN','GOTO'):
            return True
        if self.answer is not None:
            self.answer_pub.publish(String(data=json.dumps(self.answer)))
            return True
        try:
            tr=self.tf.lookup_transform('map','odom',rclpy.time.Time()).transform
        except TransformException:
            return True
        a=yaw(tr.rotation)
        x,y=task['goal']
        target=np.array([tr.translation.x+math.cos(a)*x-math.sin(a)*y,
                         tr.translation.y+math.sin(a)*x+math.cos(a)*y])
        from scipy.ndimage import distance_transform_edt, binary_closing
        free=(grid>=0)&(grid<=20)
        filled=binary_closing(free,iterations=2)&(grid<0)
        clearance=distance_transform_edt(np.pad(free|filled,1))[1:-1,1:-1]*info.resolution
        o=info.origin
        a=yaw(o.orientation)
        c,s=math.cos(a),math.sin(a)
        if task["phase"] == "GOTO":
            dx,dy = target[0]-o.position.x,target[1]-o.position.y
            col = math.floor((c*dx+s*dy)/info.resolution)
            row = math.floor((c*dy-s*dx)/info.resolution)
            if (0 <= row < info.height and 0 <= col < info.width and free[row,col]
                    and clearance[row,col] > SWEEP_RADIUS + .025):
                self.send("GOTO", tuple(map(float, target)))
            else:
                self.respond(False)
            return True
        if task['phase']=='PICK' and self.zone_odom:
            # RGB-D can see the mat through a doorway before SLAM maps the route.
            ca,sa=math.cos(yaw(tr.rotation)),math.sin(yaw(tr.rotation))
            zx,zy=self.zone_odom[:2]
            dx=tr.translation.x+ca*zx-sa*zy-o.position.x
            dy=tr.translation.y+sa*zx+ca*zy-o.position.y
            col=math.floor((c*dx+s*dy)/info.resolution)
            row=math.floor((c*dy-s*dx)/info.resolution)
            if not (0<=row<info.height and 0<=col<info.width and (free[row,col] or filled[row,col])):
                self.hint=(dx+o.position.x,dy+o.position.y)
                self.log('Mapping route to the mat before grasp')
                return False
        options=[]
        for i in range(24):
            angle=i*math.pi/12
            direction=np.array([math.cos(angle),math.sin(angle)])
            for radius in ((.40,.34,.46) if task['phase']=='PICK' else (.31,.38,.25)):
                p=target-radius*direction
                dx,dy=p-[o.position.x,o.position.y]
                col=math.floor((c*dx+s*dy)/info.resolution)
                row=math.floor((c*dy-s*dx)/info.resolution)
                if not (0<=row<info.height and 0<=col<info.width):
                    continue
                gap=clearance[row,col]
                if not free[row,col] or gap<SWEEP_RADIUS+.025 or any(math.dist(p,q)<.18 for q in self.rejected):
                    continue
                cost=math.dist(pos,p)+abs(radius-(.40 if task['phase']=='PICK' else .31))-.35*min(gap,.8)
                cost+=.2*math.cos(angle-task['attempt']*2.4) if task['attempt'] else 0.
                options.append((cost,tuple(map(float,p)),angle))
        if not options and not self.rejected:
            self.hint=target
            self.log('Surveying unmapped approach')
            return False
        if not options or len(self.rejected)>=4:
            self.respond(False)
        else:
            _,point,angle=min(options)
            self.send(task['phase'],point,angle)
        return True

    def respond(self,ok):
        self.answer=dict(session=self.task['session'],seq=self.task['seq'],ok=ok)
        self.answer_pub.publish(String(data=json.dumps(self.answer)))

    def tick(self):
        now = time.monotonic()
        pos = self.pose()
        if self.mode not in ('EXPLORE','COLLECT','SURVEY_COLLECT') or (self.mode!='EXPLORE' and not self.task) or now-self.last_state>1.5 or pos is None or now-self.last_map>20:
            self.cancel()
            self.log('Waiting for autonomous mode, /map and map -> base_footprint')
            return
        if self.active:
            if self.active in ('frontier','survey') and not self.cancelled and (
                    math.dist(pos,self.goal)<.20 or now>self.deadline-60):
                if math.dist(pos,self.goal)>=.20:
                    self.blocked.append((self.goal,now+75))
                self.cancel()
                return
            if self.active in ('PICK','RETURN') and not self.cancelled:
                # Last centimetres and residual yaw are handled by the local alignment controller.
                if math.dist(pos,self.goal)<.18 and now>self.deadline-86:
                    self.handoff=True
                    self.cancel()
                    return
            if now>self.deadline and not self.cancelled:
                self.failed = True
                self.cancel()
            return
        if now < self.next_plan:
            return
        if not self.nav.server_is_ready() or not self.spin_client.server_is_ready():
            self.log('Waiting for Nav2 navigate_to_pose and spin')
            return
        self.blocked = [(p,t) for p,t in self.blocked if t>now]
        info = self.grid.info
        o = info.origin
        grid = np.asarray(self.grid.data,dtype=np.int8).reshape(info.height,info.width)
        self.hint=None
        if self.collection(pos,grid,info,now):
            return
        if self.need_scan:
            self.need_scan = False
            # Check actual arrival, since Nav2 accepts goals within a tolerance.
            angle = yaw(o.orientation)
            dx, dy = pos[0]-o.position.x, pos[1]-o.position.y
            x = (math.cos(angle)*dx+math.sin(angle)*dy)/info.resolution
            y = (math.cos(angle)*dy-math.sin(angle)*dx)/info.resolution
            rr, cc = np.where(grid > 20)
            if np.all(np.hypot(cc+.5-x, rr+.5-y)*info.resolution > SWEEP_RADIUS + .71*info.resolution):
                self.send('spin',pos)
                return
            if self.task and self.task["phase"] == "SCAN":
                self.respond(False)
                return
            self.log('Skipping spin: obstacle in arm sweep')
            self.scanned.append(pos)  # do not repeat an unsafe spin at this viewpoint
        started = time.perf_counter()
        target = choose(grid,info.resolution,(o.position.x,o.position.y,yaw(o.orientation)),
                        pos,self.scanned,[p for p,_ in self.blocked],self.hint)
        if os.getenv("LEKIWI_MEASURE"):
            print("FRONTIER_S",time.perf_counter()-started,flush=True)
        if target:
            self.send(target[2],target[:2])
        else:
            self.log(f'No eligible viewpoint; free={np.sum(grid==0)}, size={grid.shape}, origin={o.position.x:.2f},{o.position.y:.2f}, robot={pos[0]:.2f},{pos[1]:.2f}')
            self.next_plan = now+3.


def main():
    from rclpy.signals import SignalHandlerOptions
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    node = Explorer()
    try:
        while rclpy.ok():
            rclpy.spin_once(node,timeout_sec=.25)
    except KeyboardInterrupt:
        node.timer.cancel()
        node.mode = 'STOP'
        future = node.cancel()
        if future:
            rclpy.spin_until_future_complete(node,future,timeout_sec=2.)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__=='__main__':
    main()

