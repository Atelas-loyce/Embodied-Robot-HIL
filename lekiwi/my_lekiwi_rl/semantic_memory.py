"""RGB-D observations, deduplicated cube tracking, and 3D Scene Graph memory.

Coordinates follow simulator odom, in metres.
"""
import cv2
import numpy as np


LANDMARK_KINDS = ("pillar", "crate", "bench")


def _detect_landmarks(hsv, depth, f, w, h, eye, rotation):
    """Detect persistent 3D environmental landmarks (pillars, crates, benches) from RGB-D."""
    hits = []
    # 1. Brown structures (rack_mat: pillars and benches)
    brown_mask = cv2.inRange(hsv, (8, 45, 45), (22, 165, 185))
    brown_mask = cv2.morphologyEx(brown_mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    for c in cv2.findContours(brown_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
        if cv2.contourArea(c) < 160:
            continue
        x, y, bw, bh = cv2.boundingRect(c)
        roi = np.zeros_like(brown_mask)
        cv2.drawContours(roi, [c], -1, 255, -1)
        v, u = np.where((roi & brown_mask) > 0)
        d = depth[v, u]
        good = np.isfinite(d) & (d > 0.20) & (d < 4.5)
        if good.sum() < 40:
            continue
        d, u, v = d[good], u[good], v[good]
        cam = np.stack([(u + 0.5 - w / 2) * d / f, -(v + 0.5 - h / 2) * d / f, -d], axis=-1)
        pts = cam @ rotation.T + eye
        # Keep points above floor and within obstacle height
        above = pts[(pts[:, 2] > -0.05) & (pts[:, 2] < 0.65)]
        if len(above) < 30:
            continue
        p_low = np.percentile(above, 10, axis=0)
        p_high = np.percentile(above, 90, axis=0)
        horiz_span = float(np.hypot(p_high[0] - p_low[0], p_high[1] - p_low[1]))
        z_max = float(p_high[2])
        surf_center = np.median(above, axis=0)
        # Push radially away from camera along XY ray to approximate object center
        ray_xy = surf_center[:2] - eye[:2]
        ray_norm = float(np.linalg.norm(ray_xy))
        if ray_norm < 0.05:
            continue
        unit_xy = ray_xy / ray_norm
        if horiz_span <= 0.44:
            kind = "pillar"
            offset = 0.16
        elif y > 2 and horiz_span >= 0.48:
            kind = "bench"
            offset = 0.22
        else:
            continue
        center = np.array([surf_center[0] + unit_xy[0] * offset,
                           surf_center[1] + unit_xy[1] * offset,
                           float(surf_center[2])], dtype=np.float64)
        hits.append((kind, center, (x, y, bw, bh)))

    # 2. Cyan-teal crates (crate_mat: H~100, S~118; exclude blue-gray walls H~107, S~81)
    crate_mask = cv2.inRange(hsv, (92, 100, 65), (103, 210, 195))
    crate_mask = cv2.morphologyEx(crate_mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    for c in cv2.findContours(crate_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
        area = cv2.contourArea(c)
        if area < 220 or area > 18000:
            continue
        x, y, bw, bh = cv2.boundingRect(c)
        if bw > 220:
            continue
        roi = np.zeros_like(crate_mask)
        cv2.drawContours(roi, [c], -1, 255, -1)
        v, u = np.where((roi & crate_mask) > 0)
        d = depth[v, u]
        good = np.isfinite(d) & (d > 0.20) & (d < 4.5)
        if good.sum() < 50:
            continue
        d, u, v = d[good], u[good], v[good]
        cam = np.stack([(u + 0.5 - w / 2) * d / f, -(v + 0.5 - h / 2) * d / f, -d], axis=-1)
        pts = cam @ rotation.T + eye
        above = pts[(pts[:, 2] > -0.05) & (pts[:, 2] < 0.55)]
        if len(above) < 40:
            continue
        surf_center = np.median(above, axis=0)
        ray_xy = surf_center[:2] - eye[:2]
        ray_norm = float(np.linalg.norm(ray_xy))
        if ray_norm < 0.05:
            continue
        unit_xy = ray_xy / ray_norm
        center = np.array([surf_center[0] + unit_xy[0] * 0.24,
                           surf_center[1] + unit_xy[1] * 0.24,
                           float(surf_center[2])], dtype=np.float64)
        hits.append(("crate", center, (x, y, bw, bh)))
    return hits


def detect(rgb, depth, fovy, eye, rotation):
    h, w = depth.shape
    f = .5 * h / np.tan(np.deg2rad(fovy) * .5)
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    hits = []
    for kind, lo, hi in [('cube', (16, 110, 100), (40, 255, 255)),
                         ('zone', (42, 75, 60), (88, 255, 255))]:
        mask = cv2.inRange(hsv, lo, hi)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        contours = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
        for c in sorted(contours, key=cv2.contourArea, reverse=True):
            if cv2.contourArea(c) < (20 if kind == 'cube' else 80):
                continue
            x, y, a, b = cv2.boundingRect(c)
            roi = np.zeros_like(mask)
            cv2.drawContours(roi, [c], -1, 255, -1)
            v, u = np.where((roi & mask) > 0)
            d = depth[v, u]
            good = np.isfinite(d) & (d > .01) & (d < 6)
            if good.sum() < 10:
                continue
            d, u, v = d[good], u[good], v[good]
            if kind == 'cube':
                d = np.median(d) + .014
                u, v = u.mean(), v.mean()
            cam = np.stack([(u + .5 - w / 2) * d / f, -(v + .5 - h / 2) * d / f, -d], axis=-1)
            points = cam @ rotation.T + eye
            if kind == 'zone':
                # Partial mats bias the centroid. Require both known 56 cm spans.
                floor = points[abs(points[:, 2] + .096) < .035]
                if len(floor) < 40:
                    continue
                low, high = np.percentile(floor, [1, 99], axis=0)
                if np.any(abs((high - low)[:2] - .56) > .085):
                    continue
                points = (low + high) / 2
            hits.append((kind, points, (x, y, a, b)))
    hits.extend(_detect_landmarks(hsv, depth, f, w, h, eye, rotation))
    return hits


class Memory:
    def __init__(self):
        self.zone = None
        self.cubes = []
        self.landmarks = []
        self.target = None

    def inside(self, p):
        return self.zone is not None and max(abs(p[:2] - np.array(self.zone["xyz"][:2]))) <= .30

    def _find_nearest(self, pool, p, max_dist):
        best, best_d = None, max_dist
        for q in pool:
            d = float(np.linalg.norm(p[:2] - np.array(q['xyz'][:2])))
            if d < best_d:
                best, best_d = q, d
        return best

    def _merge_duplicate_cubes(self):
        """Merge drifted duplicate non-held cube tracks that converged within 18 cm."""
        i = 0
        while i < len(self.cubes):
            a = self.cubes[i]
            if a.get('status') in ('held', 'duplicate'):
                i += 1
                continue
            j = i + 1
            while j < len(self.cubes):
                b = self.cubes[j]
                if b.get('status') in ('held', 'duplicate'):
                    j += 1
                    continue
                dist = float(np.linalg.norm(np.array(a['xyz'][:2]) - np.array(b['xyz'][:2])))
                if dist < 0.18:
                    # Keep the earlier-discovered track, fold observation count into it
                    keep, drop = (a, b) if a.get('first_seen', 0) <= b.get('first_seen', 0) else (b, a)
                    keep['seen'] = int(keep.get('seen', 1)) + int(drop.get('seen', 1))
                    keep['last_seen'] = max(float(keep.get('last_seen', 0)), float(drop.get('last_seen', 0)))
                    if drop.get('status') == 'in_zone':
                        keep['status'] = 'in_zone'
                    drop['status'] = 'duplicate'
                j += 1
            i += 1

    def observe(self, hits, now, state):
        for kind, p, _ in hits:
            if kind == 'zone':
                self.zone = self.update(self.zone, p, now)
        for kind, p, _ in hits:
            if kind in LANDMARK_KINDS:
                same_cat = [lm for lm in self.landmarks if lm['category'] == kind]
                match = self._find_nearest(same_cat, p, max_dist=0.55)
                if match is None:
                    cat_idx = len(same_cat) + 1
                    match = dict(id=f"{kind}_{cat_idx}", category=kind, first_seen=float(now))
                    self.landmarks.append(match)
                self.update(match, p, now, alpha=0.15)
                continue
            if kind != 'cube' or abs(p[2] + .086) > .035 or state in ('DROP', 'GRASP'):
                continue
            if state == 'CARRY' and self.target and np.linalg.norm(p[:2] - self.target['xyz'][:2]) < .14:
                continue
            active_pool = [q for q in self.cubes if q['status'] not in ('held', 'duplicate')]
            match = None
            # Post-drop snap: cubes dropped inside the green zone roll 10-25cm from pinch_center.
            if self.inside(p):
                zone_pool = [q for q in active_pool if q['status'] in ('in_zone', 'released')
                             or self.inside(np.array(q['xyz']))]
                match = self._find_nearest(zone_pool, p, max_dist=0.36)
            if match is None:
                match = self._find_nearest(active_pool, p, max_dist=0.22)
            if match is None:
                match = dict(id=len(self.cubes) + 1, first_seen=float(now))
                self.cubes.append(match)
            self.update(match, p, now)
            match['status'] = 'available'
        for q in self.cubes:
            if q['status'] == 'available' and self.inside(np.array(q['xyz'])):
                q['status'] = 'in_zone'
        self._merge_duplicate_cubes()

    @staticmethod
    def update(q, p, now, alpha=0.2):
        if q is None:
            q = {}
        n = q.get('seen', 0)
        q.update(xyz=(p if not n else (1.0 - alpha) * np.array(q['xyz']) + alpha * p).tolist(),
                 seen=n + 1, last_seen=now)
        return q

    def held(self, p):
        candidates = [q for q in self.cubes if q['status'] == 'available']
        self.target = min(candidates, key=lambda q: np.linalg.norm(p[:2] - q['xyz'][:2]), default=None)
        if self.target is not None and np.linalg.norm(p[:2] - self.target['xyz'][:2]) < .45:
            self.target['status'] = 'held'
        else:
            self.target = None

    def release(self, p, status):
        if self.target:
            self.target.update(status=status, xyz=p.tolist())
            self.target = None

    def snapshot(self):
        return dict(frame_id='odom', zone=self.zone, cubes=self.cubes, landmarks=self.landmarks)
