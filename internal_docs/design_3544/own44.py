"""Two or three random boxes / plates that touch, overlap, contain each other or stay apart. Names made before; afterwards the
area and edge length held by group, label and part must be those of the drawn shape, and every piece must lie on it."""
import sys,random,time,warnings,os,tempfile; warnings.simplefilter('ignore')
import gmsh
from apeGmsh import apeGmsh
os.chdir(tempfile.mkdtemp()); rnd=random.Random(int(sys.argv[1])); T=time.time(); lim=float(sys.argv[2]); ops=sys.argv[3].split(',')
stat={}; why={}
def size(d,ts): return sum(gmsh.model.occ.getMass(d,t) for t in ts)
def box(rnd,three): 
    a=[rnd.choice((0,.5,1,1.5)) for _ in range(3)]; b=[rnd.choice((.5,1,1.5,2)) for _ in range(3)]
    return a,b if three else (a[:2]+[0],b[:2]+[0])
while time.time()-T<lim:
    three=rnd.random()<.6; op=rnd.choice(ops); g=apeGmsh(model_name='r',verbose=False,_artifacts=False).begin(); G=g.model.geometry; S=[]
    try:
        gmsh.option.setNumber('General.Terminal',0)
        for i in range(rnd.choice((2,2,3))):
            a=[rnd.choice((0,.5,1,1.5)) for _ in range(3)]; b=[rnd.choice((.5,1,1.5,2)) for _ in range(3)]
            if not three: a[2]=0
            n='ABC'[i]
            with g.parts.part(n): t=G.add_box(*a,*b) if three else G.add_rectangle(*a,*b[:2])
            g.model.sync(); top=3 if three else 2
            fs=[x for _,x in gmsh.model.getBoundary([(top,t)],oriented=False)]
            es=sorted({x for _,x in gmsh.model.getBoundary([(top,t)],combined=False,oriented=False,recursive=False)}) if not three else sorted({x for _,x in gmsh.model.getBoundary([(2,f) for f in fs],combined=False,oriented=False)})
            for d,ts in (((2,fs),(1,es)) if three else ((1,es),)):
                g.physical.add(d,ts,name=f'g{n}{d}'); g.labels.add(d,ts,f'l{n}{d}')
            right={2:2*(b[0]*b[1]+b[1]*b[2]+b[0]*b[2]),1:4*sum(b)} if three else {1:2*(b[0]+b[1])}
            S.append([n,a,b,right,[0,0,0]])
        top=3 if three else 2
        def tops(): return [x for _,x in gmsh.model.getEntities(top)]
        if op=='fragment_all': g.parts.fragment_all()
        if op=='fragment_top': g.parts.fragment_all(dim=top)
        if op=='boolean': g.model.boolean.fragment(tops()[:1],tops()[1:],dim=top)
        if op=='dups': g.model.queries.remove_duplicates()
        if op=='two': g.parts.fragment_all(); g.parts.fragment_all(dim=top)
        if op=='slice': g.parts.fragment_all(); G.slice(axis='x',offset=.75)
        if op=='move':
            g.parts.fragment_all(); g.model.transforms.translate(tops(),5,0,0,dim=top)
            for s in S: s[4]=[5,0,0]
        g.model.sync(); bad=[]
        for n,a,b,right,mv in S:
            lo=[a[i]+mv[i]-1e-5 for i in range(3)]; hi=[a[i]+mv[i]+(b[i] if three or i<2 else 0)+1e-5 for i in range(3)]
            for d,r in right.items():
                held={}
                for k,f in (('group',lambda:g.physical.entities(f'g{n}{d}')),('label',lambda:g.labels.entities(f'l{n}{d}')),('part',lambda:g.parts.get(n).entities.get(d,[]))):
                    try:
                        ts=[x[1] if isinstance(x,tuple) else x for x in f()]; 
                        if k=='part' and op!='move' and op!='slice' or k!='part': 
                            m=size(d,ts); off=[t for t in ts if any(c<l-1e-5 or c>h+1e-5 for c,l,h in zip(gmsh.model.occ.getCenterOfMass(d,t),lo,hi))]
                            if k!='part' and (abs(m-r)>1e-6*max(1,r) or len(set(ts))!=len(ts) or off): bad.append(f'{k}{d} {m:.2f}/{r:.2f}'+(' off' if off else ''))
                            if k=='part' and (m<r-1e-6 or off): bad.append(f'part{d} {m:.2f}<{r:.2f}'+(' off' if off else ''))
                    except Exception as e: bad.append(f'{k}{d} {type(e).__name__}')
    except Exception as e: bad=[f'RAISED {type(e).__name__}: {str(e)[:90]}']
    try: g.end()
    except Exception: gmsh.finalize() if gmsh.isInitialized() else None
    s=stat.setdefault(op,[0,0]); s[0]+=1; s[1]+=bool(bad)
    if bad: k=op+': '+bad[0].split(' ')[0]+(' '+bad[0][7:95] if bad[0].startswith('RAISED') else ''); why[k]=why.get(k,0)+1
print('RESULT',{k:f'{v[1]} wrong of {v[0]}' for k,v in stat.items()},dict(sorted(why.items(),key=lambda x:-x[1])[:6]),file=sys.stderr)
