"""RGB-D observations and session memory. Coordinates follow simulator odom, in metres."""
import cv2
import numpy as np


def detect(rgb, depth, fovy, eye, rotation):
    h, w = depth.shape
    f = .5*h / np.tan(np.deg2rad(fovy)*.5)
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    hits = []
    for kind, lo, hi in [('cube', (16,110,100), (40,255,255)),
                         ('zone', (42,75,60), (88,255,255))]:
        mask = cv2.inRange(hsv, lo, hi)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3,3), np.uint8))
        contours = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
        for c in sorted(contours, key=cv2.contourArea, reverse=True):
            if cv2.contourArea(c) < (20 if kind == 'cube' else 80):
                continue
            x,y,a,b = cv2.boundingRect(c)
            roi = np.zeros_like(mask)
            cv2.drawContours(roi, [c], -1, 255, -1)
            v,u = np.where((roi & mask) > 0)
            d = depth[v,u]
            good = np.isfinite(d) & (d > .01) & (d < 6)
            if good.sum() < 10:
                continue
            d,u,v = d[good],u[good],v[good]
            if kind == 'cube':
                d = np.median(d) + .014
                u,v = u.mean(),v.mean()
            cam = np.stack([(u+.5-w/2)*d/f, -(v+.5-h/2)*d/f, -d], axis=-1)
            points = cam @ rotation.T + eye
            if kind == 'zone':
                # Partial mats bias the centroid. Require both known 56 cm spans.
                floor = points[abs(points[:,2]+.096) < .035]
                if len(floor) < 40:
                    continue
                low, high = np.percentile(floor, [1,99], axis=0)
                if np.any(abs((high-low)[:2]-.56) > .085):
                    continue
                points = (low+high)/2
            hits.append((kind, points, (x,y,a,b)))
    return hits


class Memory:
    def __init__(self):
        self.zone = None
        self.cubes = []
        self.target = None

    def inside(self, p):
        return self.zone is not None and max(abs(p[:2]-np.array(self.zone["xyz"][:2]))) <= .30

    def observe(self, hits, now, state):
        for kind,p,_ in hits:
            if kind == 'zone':
                self.zone = self.update(self.zone, p, now)
        for kind,p,_ in hits:
            if kind != 'cube' or abs(p[2]+.086) > .035 or state in ('DROP', 'GRASP'):
                continue
            if state == 'CARRY' and self.target and np.linalg.norm(p[:2]-self.target['xyz'][:2]) < .14:
                continue
            match = next((q for q in self.cubes if q['status'] != 'held'
                          and np.linalg.norm(p[:2]-q['xyz'][:2]) < .12), None)
            if match is None:
                match = dict(id=len(self.cubes)+1)
                self.cubes.append(match)
            self.update(match, p, now)
            match['status'] = 'available'
        for q in self.cubes:
            if q['status'] == 'available' and self.inside(np.array(q['xyz'])):
                q['status'] = 'in_zone'

    @staticmethod
    def update(q, p, now):
        if q is None:
            q = {}
        n = q.get('seen',0)
        q.update(xyz=(p if not n else .8*np.array(q['xyz'])+.2*p).tolist(),
                 seen=n+1, last_seen=now)
        return q

    def held(self, p):
        candidates = [q for q in self.cubes if q['status']=='available']
        self.target = min(candidates, key=lambda q: np.linalg.norm(p[:2]-q['xyz'][:2]), default=None)
        if self.target is not None and np.linalg.norm(p[:2]-self.target['xyz'][:2]) < .45:
            self.target['status'] = 'held'
        else:
            self.target = None

    def release(self, p, status):
        if self.target:
            self.target.update(status=status, xyz=p.tolist())
            self.target = None

    def snapshot(self):
        return dict(frame_id='odom', zone=self.zone, cubes=self.cubes)
