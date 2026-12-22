"""Collection decisions use camera observations and odometry only."""
import math
import uuid
import numpy as np


class Mission:
    limit = 3

    def __init__(self, survey=False):
        self.survey = survey
        self.ready = not survey
        self.session = uuid.uuid4().hex
        self.seq = 0
        self.phase = 'SEARCH'
        self.target = None
        self.goal = None
        self.delivered = set()
        self.retry = {}
        self.until = 0.
        self.attempt = 0
        self.return_retry = 0
        self.stationary = 0

    def set(self, phase, goal=None):
        self.phase = phase
        self.goal = None if goal is None else list(map(float,goal[:2]))
        self.seq += 1
        self.stationary = 0
        print(f'[Mission] {phase} target={self.goal} verified={len(self.delivered)}/{self.limit}',flush=True)

    def snapshot(self):
        return dict(session=self.session, seq=self.seq, phase=self.phase, goal=self.goal,
                    attempt=self.attempt, delivered=len(self.delivered), survey=self.survey)

    def search(self, mem, pos, t):
        if t < self.until or not mem.zone or mem.zone['seen'] < 2:
            return
        cubes = [q for q in mem.cubes if q['status']=='available' and q['seen']>=2
                 and not mem.inside(np.asarray(q['xyz']))]
        if len(cubes)+len(self.delivered)>=3:
            self.ready=True
        candidates=[q for q in cubes if self.retry.get(q['id'],0)<=t]
        if not candidates or not self.ready:
            return
        self.target=min(candidates,key=lambda q:math.dist(pos[:2],q['xyz'][:2]))
        self.set('PICK',self.target['xyz'])

    def failure(self,t):
        if self.phase in ('ALIGN','GRASP'):
            self.target['status']='unconfirmed'
        self.retry[self.target['id']]=t+12
        self.attempt+=1
        self.until=t+1
        self.set('SEARCH')

    def reply(self, msg, t):
        if not msg or msg.get('session')!=self.session or msg.get('seq')!=self.seq:
            return
        if self.phase not in ('PICK','RETURN'):
            return
        if not msg.get('ok'):
            if self.phase=='PICK':
                self.failure(t)
            else:
                self.attempt+=1
                self.return_retry=t+2.
                self.set('WAIT',self.goal)
            return
        self.until=t+7.
        self.set('ALIGN' if self.phase=='PICK' else 'PLACE',self.goal)

    def align(self, pos, yaw, pinch, t):
        x,y=np.asarray(self.goal)-pos[:2]
        a=math.atan2(y,x)-yaw
        a=math.atan2(math.sin(a),math.cos(a))
        if self.phase=='PLACE':
            # Stop when the carried cube itself is over the mat.
            delta=np.asarray(self.goal)-pinch[:2]
            if np.max(abs(delta))<.16:
                self.stationary+=1
                return (0.,0.,0.)
            self.stationary=0
            c,s=math.cos(yaw),math.sin(yaw)
            return tuple(np.clip([c*delta[0]+s*delta[1],c*delta[1]-s*delta[0],0],-.09,.09))
        error=math.hypot(x,y)-.40
        if abs(a)<.07 and abs(error)<.045:
            self.stationary+=1
            return (0.,0.,0.)
        self.stationary=0
        return (float(np.clip(error,-.08,.08)) if abs(a)<.18 else 0.,0.,float(np.clip(2*a,-.6,.6)))


    @staticmethod
    def clearance(ranges):
        # Pure translation away from nearby surfaces. Never turn near a wall.
        d=np.asarray(ranges)
        angles=np.linspace(-np.pi,np.pi,len(d),endpoint=False)
        rays=np.stack((np.cos(angles),np.sin(angles)),axis=1)
        away=-np.maximum(.47-d,0) @ rays
        norm=np.linalg.norm(away)
        if not np.isfinite(norm) or norm<1e-4:
            return (0.,0.,0.)
        direction=away/norm
        if np.any((rays@direction>.25)&(d<.40)):
            return (0.,0.,0.)
        return (*(.085*direction),0.)
