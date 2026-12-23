"""Pure occupancy-grid planner. Coordinates in metres in the map frame."""
from patrol_shape import SWEEP_RADIUS, TRANSIT_RADIUS
import math
import numpy as np
from scipy import ndimage as nd


def choose(grid, res, origin, robot, scanned, blocked, hint=None):
    x, y, yaw = origin
    c, s = math.cos(yaw), math.sin(yaw)
    dx, dy = robot[0]-x, robot[1]-y
    start = (math.floor((c*dy-s*dx)/res), math.floor((c*dx+s*dy)/res))
    if not all(0 <= a < b for a,b in zip(start, grid.shape)):
        return None
    free = (grid >= 0) & (grid <= 20)
    # Single-scan SLAM may leave narrow unsampled gaps between rays.
    # Bridge only tiny unknown holes for clearance; never target unknown cells.
    filled = nd.binary_closing(free, iterations=2) & (grid < 0)
    # Transit between pillars needs less space than a full scan at the goal.
    clearance = nd.distance_transform_edt(np.pad(free | filled, 1))[1:-1,1:-1]*res
    safe = clearance >= TRANSIT_RADIUS + res*.35
    if not safe[start]:
        if not free[start] or not safe.any():
            return None
        near = nd.distance_transform_edt(~safe, return_indices=True)[1][:,start[0],start[1]]
        if math.dist(start, near)*res > .16:
            return None
        start = tuple(near)
    reach = nd.binary_propagation(seed_at(start, grid.shape), mask=safe)
    rows, cols = np.where(reach)
    X = x + ((cols+.5)*c-(rows+.5)*s)*res
    Y = y + ((cols+.5)*s+(rows+.5)*c)*res
    dist = np.hypot(X-robot[0], Y-robot[1])
    bias = 0. if hint is None else .95*np.hypot(X-hint[0],Y-hint[1])
    # A short advance can reveal a doorway even if a full turn does not fit.
    valid = (dist >= .34) & free[rows,cols]
    obstacle_distance = nd.distance_transform_edt(np.pad(grid<=20,1))[1:-1,1:-1]*res
    spin_safe = obstacle_distance[rows,cols] >= SWEEP_RADIUS + .045
    for a,b in blocked:
        valid &= np.hypot(X-a,Y-b) > .55
    fresh = np.full(len(X), np.inf)
    for a,b in scanned:
        fresh = np.minimum(fresh, np.hypot(X-a,Y-b))
    if not valid.any():
        return None
    frontier = free & nd.binary_dilation((grid < 0) & ~filled)
    groups, count = nd.label(frontier, np.ones((3,3)))
    options = []
    for i, box in enumerate(nd.find_objects(groups), 1):
        rr, cc = np.where(groups[box] == i)
        if len(rr)*res < .18:
            continue
        rr += box[0].start
        cc += box[1].start
        # Query actual boundary cells; the centroid can lie behind a wall.
        from scipy.spatial import cKDTree
        gap, _ = cKDTree(np.column_stack((rr,cc))).query(np.column_stack((rows,cols)))
        gap *= res
        allowed = valid & (fresh > .42) & (gap < .85)
        if allowed.any():
            cost = np.where(allowed, bias + .45*(~spin_safe) + .35*dist + 2*gap - .25*clearance[rows,cols], np.inf)
            j = cost.argmin()
            options.append((cost[j]-.4*min(len(rr)*res,2.),j))
    if options:
        _, j = min(options)
        kind = 'frontier'
    else:
        # A laser can map a whole room before the RGB-D camera sees its floor.
        valid &= (fresh > .68) & spin_safe
        if not valid.any():
            return None
        j = np.argmax(np.where(valid, np.minimum(fresh,1.6) + .5*clearance[rows,cols] - .3*dist - bias, -np.inf))
        kind = 'survey'
    return float(X[j]), float(Y[j]), kind


def seed_at(cell, shape):
    seed = np.zeros(shape, bool)
    seed[cell] = True
    return seed

