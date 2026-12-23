"""Run with python -m my_lekiwi_rl.check_mission. No ROS, GPU or serial port."""
import numpy as np
from .semantic_memory import Memory
from .collection import Mission


def see(m,kind,xy):
    for i in range(2):
        m.observe([(kind,np.array([*xy,-.086]),None)],i,'NAVIGATE')


def test():
    for survey in [True,False]:
        mem=Memory()
        job=Mission(survey)
        pos=np.zeros(3)
        see(mem,'cube',(.4,0))
        job.search(mem,pos,1)
        assert job.phase=='SEARCH'
        see(mem,'zone',(.9,.6))
        job.search(mem,pos,2)
        if survey:
            assert job.phase=='SEARCH'
            see(mem,'cube',(-.6,.3))
            see(mem,'cube',(.75,-.3))
            job.search(mem,pos,3)
        assert job.phase=='PICK' and job.target['id']==1
        msg=dict(seq=job.seq,session='stale',ok=True)
        job.reply(msg,4)
        assert job.phase=='PICK'
        msg.update(session=job.session)
        job.reply(msg,4)
        assert job.phase=='ALIGN'
        assert job.align(pos,0,pos,4)==(0.,0.,0.)
        job.failure(5)
        assert job.phase=='SEARCH' and job.target['status']=='unconfirmed'
        job.set('RETURN',mem.zone['xyz'])
        job.reply(msg,6)
        assert job.phase=='RETURN'
        msg.update(seq=job.seq)
        job.reply(msg,7)
        assert job.phase=='PLACE'
        assert job.align(pos,0,np.array([.91,.59,0.]),7)==(0.,0.,0.)
    rays=np.full(360,np.inf)
    rays[170:191]=.26
    x,y,w=Mission.clearance(rays)
    assert x<0 and abs(y)<1e-6 and w==0
    rays[0]=.35
    assert Mission.clearance(rays)==(0.,0.,0.)
    print('PASS mode gates, stale results, recovery and alignment')


if __name__=='__main__':
    test()

