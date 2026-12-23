from .lekiwi_patrol_sim import load_patrol_model, ARM_JOINTS, ARM_HOME
from .patrol_shape import FOOTPRINT, SWEEP_RADIUS
import numpy as np
import mujoco
m=load_patrol_model()
d=mujoco.MjData(m)
d.qpos[:7]=[0,0,-.065,1,0,0,0]
for j,v in zip((*ARM_JOINTS,'Jaw'), (*ARM_HOME,.8)):
 d.joint(j).qpos[0]=v;d.ctrl[m.actuator(j).id]=v
mujoco.mj_forward(m,d)
def cloud():
 for i in range(m.ngeom):
    g=m.geom(i)
    if m.body_rootid[g.bodyid[0]]!=m.body('base_plate_layer_1_link').id or not (g.contype[0] or g.conaffinity[0]):continue
    if g.type[0]==mujoco.mjtGeom.mjGEOM_MESH:
        k=g.dataid[0];a=m.mesh_vertadr[k];p=m.mesh_vert[a:a+m.mesh_vertnum[k]]@d.geom_xmat[i].reshape(3,3).T+d.geom_xpos[i]
    else:
        h=np.empty(3);mu=m.geom_aabb[i]
        h=abs(d.geom_xmat[i].reshape(3,3))@mu[3:]
        p=d.geom_xpos[i]+np.array([[1,1,1],[-1,1,1],[-1,-1,1],[1,-1,1]])*h
    yield i,p

def test():
    polygon=np.asarray(FOOTPRINT)
    edges=np.roll(polygon,-1,axis=0)-polygon
    normals=edges[:,[1,0]]*[1,-1]
    normals/=np.linalg.norm(normals,axis=1)[:,None]
    for i,p in cloud():
        margin=(polygon*normals).sum(1)-p[:,:2]@normals.T
        assert margin.min()>=0,(m.geom(i).name,margin.min())
    print("All cruise collision geometries enclosed. Sweep radius",SWEEP_RADIUS)
    for x,y,a,name in [(2.9795,-2.1448,2*np.arctan2(.54024,.84151),'obs_crate_2'),
                       (-1.476,-1.46,0.,'obs_crate_0')]:
        g=d.geom(name)
        b=g.xmat.reshape(3,3)[:2,:2]
        box=(np.array([[1,1],[-1,1],[-1,-1],[1,-1]])*m.geom(name).size[:2])@b.T+g.xpos[:2]
        dist=np.linalg.norm(np.maximum(abs((np.array([x,y])-g.xpos[:2])@b)-m.geom(name).size[:2],0))
        assert .22<dist<SWEEP_RADIUS
        def hits(offset, angle):
            c,s=np.cos(angle),np.sin(angle)
            rot=np.array([[c,-s],[s,c]])
            axes=np.vstack((normals@rot.T,b.T))
            A=((polygon+[offset,0])@rot.T+[x,y])@axes.T
            B=box@axes.T
            return np.all((A.max(0)>=B.min(0)) & (A.min(0)<=B.max(0)))
        assert hits(0,a)
        print(name,'center gap',round(dist,3),'forward margin',max(k for k in range(150) if hits(-k*.001,a)),'mm')
        assert any(hits(0,t) for t in np.linspace(0,2*np.pi,361))

if __name__=='__main__':
    test()

