import sys,time,warnings,os,tempfile; warnings.simplefilter('ignore')
import gmsh
from apeGmsh import apeGmsh, Part
os.chdir(tempfile.mkdtemp()); k=sys.argv[1]; n=int(sys.argv[2]); g=apeGmsh(model_name='r',verbose=False,_artifacts=False).begin(); gmsh.option.setNumber('General.Terminal',0)
if k=='add':
    with Part('col') as p: p.model.geometry.add_box(0,0,0,.5,.5,3,label='c')
    t=time.time()
    for i in range(n): g.parts.add(p,translate=(2.*(i%15),2.*(i//15),0),label=f'c{i}')
elif k in('named','bare'):
    t=time.time(); 
    for i in range(n):
        v=g.model.geometry.add_box(0,0,0,.5,.5,3,**({'label':f'c{i}'} if k=='named' else {})); g.model.transforms.translate(v,2.*(i%15),2.*(i//15),0,dim=3)
elif k=='once':
    v=[g.model.geometry.add_box(2.*(i%15),2.*(i//15),0,.5,.5,3,label=f'c{i}') for i in range(n)]; g.model.sync(); t=time.time(); g.model.transforms.translate(v,1,0,0,dim=3)
elif k=='frag':
    v=[g.model.geometry.add_box(.5*(i%15),.5*(i//15),0,.5,.5,3,label=f'c{i}') for i in range(n)]; g.model.sync(); t=time.time(); g.parts.fragment_all()
g.model.sync(); print(f'RESULT {k} {n}: {time.time()-t:.2f} s',file=sys.stderr)
