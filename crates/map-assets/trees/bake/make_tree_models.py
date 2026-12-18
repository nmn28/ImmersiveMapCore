#!/usr/bin/env python3
# Copyright (c) 2025-2026 Artem Bobkin.
# SPDX-License-Identifier: MIT
"""Writes the palm, the conifer, the umbrella pine and the acacia beside this
folder, in the format of ../README.md. Needs nothing but Python. The README's
sizes and digests, and the crate's test, change with a model."""
import math,os,random,struct
def sub(a,b):return [a[i]-b[i] for i in range(3)]
def cross(a,b):return [a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]]
def norm(a):
    l=math.sqrt(sum(x*x for x in a)) or 1;return [x/l for x in a]
class Mesh:
    def __init__(s):s.V=[];s.I=[];s.key={}
    def vert(s,p,n,up,trunk):
        k=(tuple(round(x,4) for x in p),tuple(round(x*127) for x in n),round(up*255),trunk)
        if k not in s.key:s.key[k]=len(s.V);s.V.append((p,n,up,trunk))
        return s.key[k]
    def flat(s,ps,ups,trunk,soft=None):
        n=norm(cross(sub(ps[1],ps[0]),sub(ps[2],ps[0])))
        if soft:n=norm([n[i]*.55+soft[i]*.45 for i in range(3)])
        s.I+= [s.vert(p,n,u,trunk) for p,u in zip(ps,ups)]
OUT=os.path.join(os.path.dirname(os.path.abspath(__file__)),'..')
TOP=7.6
def lean(z):t=z/TOP;return (0.45*t*t,0.12*t*t)
def trunk(m,sides,rings):
    prof=[(0,.34),(.5,.25)]+[(TOP*(k+1)/(rings+1),.2 if k%2 else .235) for k in range(1,rings)]+[(TOP-.25,.24),(TOP+.1,.34)]
    prof=[p for i,p in enumerate(prof) if i==0 or p[0]>prof[i-1][0]]
    def pt(i,k):
        z,r=prof[i];a=2*math.pi*k/sides;x,y=lean(z);return [x+r*math.cos(a),y+r*math.sin(a),z]
    def n(k):a=2*math.pi*k/sides;return [math.cos(a),math.sin(a),.05]
    for i in range(len(prof)-1):
        for k in range(sides):
            q=[(i,k),(i,k+1),(i+1,k+1),(i+1,k)]
            ids=[m.vert(pt(a,b%sides),norm(n(b%sides)),prof[a][0]/TOP,1) for a,b in q]
            m.I+=[ids[0],ids[1],ids[2],ids[0],ids[2],ids[3]]
def frond(m,az,rise,length,droop,width,segs):
    cx,cy=lean(TOP);d=[math.cos(az),math.sin(az)];side=[-d[1],d[0]]
    def spine(t):
        out=length*(t-.12*t*t);z=TOP+math.sin(rise)*length*t-droop*t*t
        return [cx+d[0]*out*math.cos(rise),cy+d[1]*out*math.cos(rise),z]
    def wid(t):return width*(math.sin(math.pi*min(t*.82+.14,1)))
    rows=[]
    for i in range(segs+1):
        t=i/segs;c=spine(t);w=wid(t) if i<segs else 0;h=w*.62
        l=[c[0]+side[0]*w,c[1]+side[1]*w,c[2]-h];r=[c[0]-side[0]*w,c[1]-side[1]*w,c[2]-h]
        rows.append((l,c,r,t))
    up=lambda t:min(1,max(0,.95-.55*t+.25*math.sin(rise)))
    under=lambda t:.12
    soft=[0,0,1]
    for a,b in zip(rows,rows[1:]):
        la,ca,ra,ta=a;lb,cb,rb,tb=b;last=b is rows[-1]
        if last:
            m.flat([la,ca,cb],[up(ta)*.8,up(ta),up(tb)],0,soft) if False else None
            m.flat([ca,la,cb],[up(ta),up(ta)*.75,up(tb)],0,soft)
            m.flat([ra,ca,cb],[up(ta)*.75,up(ta),up(tb)],0,soft)
            m.flat([la,ra,cb],[under(ta)]*3,0)
        else:
            m.flat([ca,la,lb],[up(ta),up(ta)*.75,up(tb)*.75],0,soft);m.flat([ca,lb,cb],[up(ta),up(tb)*.75,up(tb)],0,soft)
            m.flat([ra,ca,cb],[up(ta)*.75,up(ta),up(tb)],0,soft);m.flat([ra,cb,rb],[up(ta)*.75,up(tb),up(tb)*.75],0,soft)
            m.flat([la,ra,rb],[under(ta)]*3,0);m.flat([la,rb,lb],[under(ta)]*3,0)
def palm(near):
    m=Mesh()
    trunk(m,7 if near else 4,6 if near else 1)
    if near:
        for k in range(10):frond(m,2*math.pi*k/10+.1*(k%3),.42+.08*(k%2),3.3+.25*(k%3),3.0+.35*(k%2),.5,3)
        for k in range(6):frond(m,2*math.pi*(k+.45)/6,.98,2.7,1.5,.42,2)
    else:
        for k in range(8):frond(m,2*math.pi*k/8,.45,3.4,3.0,.62,2)
        for k in range(3):frond(m,2*math.pi*(k+.4)/3,1.0,2.6,1.4,.6,1)
    return m
def tube(m,path,sides,H):
    for (x0,y0,z0,r0),(x1,y1,z1,r1) in zip(path,path[1:]):
        def p(x,y,z,r,k):a=2*math.pi*(k%sides)/sides;return [x+r*math.cos(a),y+r*math.sin(a),z]
        def n(k):a=2*math.pi*(k%sides)/sides;return norm([math.cos(a),math.sin(a),.05])
        for k in range(sides):
            i=[m.vert(p(x0,y0,z0,r0,k),n(k),z0/H,1),m.vert(p(x0,y0,z0,r0,k+1),n(k+1),z0/H,1),m.vert(p(x1,y1,z1,r1,k+1),n(k+1),z1/H,1),m.vert(p(x1,y1,z1,r1,k),n(k),z1/H,1)]
            m.I+=[i[0],i[1],i[2],i[0],i[2],i[3]]
def lathe(m,c,rings,sides,z0,z1,wob=0,seed=1):
    # rings of (radius, z, normal z), closed at radius 0; smooth normals.
    rnd=random.Random(seed);w=[1+wob*(rnd.random()*2-1) for _ in range(sides)]
    def v(i,k):
        r,z,nz=rings[i];k%=sides;a=2*math.pi*k/sides+0;rr=r*w[k]
        s=math.sqrt(max(0,1-nz*nz));return m.vert([c[0]+rr*math.cos(a),c[1]+rr*math.sin(a),z],[math.cos(a)*s,math.sin(a)*s,nz] if r else [0,0,1 if nz>0 else -1],(z-z0)/(z1-z0),0)
    for i in range(len(rings)-1):
        for k in range(sides):
            
            if rings[i][:2]==rings[i+1][:2]:continue
            a,b,c2,d=v(i,k),v(i,k+1),v(i+1,k+1),v(i+1,k)
            if rings[i][0]:m.I+=[a,b,c2]
            if rings[i+1][0]:m.I+=[a,c2,d]
            elif not rings[i][0]:pass
def spruce(near):
    m=Mesh();H=9.0;tube(m,[(0,0,0,.2),(0,0,1.6,.14)],6 if near else 4,H);s=11 if near else 6
    tiers=[(1.1,4.0,2.0),(2.7,5.6,1.65),(4.3,7.2,1.25),(5.9,9.0,.85)] if near else [(1.1,5.4,1.95),(4.0,9.0,1.3)]
    for i,(b,t,r) in enumerate(tiers):
        lathe(m,(0,0),[(0,b+.35,-1),(r,b,-.35),(r,b,.45),(0,t,.5)],s,.2,H)
    return m
def umbrella(near):
    m=Mesh();H=9.0;n=7 if near else 4
    tube(m,[(0,0,0,.3),(.12,0,3,.22),(.05,.05,6.4,.17)] if near else [(0,0,0,.3),(.05,.05,6.4,.18)],n,H)
    if near:
        for k in range(4):
            a=2*math.pi*k/4+.4;tube(m,[(.07,.03,4.9,.1),(1.5*math.cos(a),1.5*math.sin(a),6.7,.06)],3,H)
    s=13 if near else 7
    R=[(0,6.75,-1),(2.2,6.35,-.85),(3.35,6.85,-.1),(2.9,7.75,.6),(1.6,8.6,.88),(0,8.95,1)] if near else [(0,6.6,-1),(3.3,6.8,-.1),(2.3,8.2,.7),(0,8.95,1)]
    lathe(m,(0,0),R,s,6.35,8.95,.09,3);return m
def acacia(near):
    m=Mesh();H=6.6;n=6 if near else 4
    tube(m,[(0,0,0,.26),(.15,.05,2.1,.19)],n,H)
    pads=[((-1.35,.35),5.0,1.95,.95),((1.5,-.5),5.45,1.9,.95),((.25,1.35),5.75,1.6,.85)] if near else [((0,.1),5.2,3.1,1.35)]
    for i,(c,z,r,h) in enumerate(pads):
        tube(m,[(.15,.05,2.0,.14),(c[0]*.75,c[1]*.75,z+.12,.07)],4 if near else 3,H)
        R=[(0,z+.12,-1),(r,z+.18,-.3),(r*.8,z+h*.62,.75),(0,z+h,1)] if near else [(0,z+.1,-1),(r,z+.25,-.1),(0,z+h,.9)]
        lathe(m,c,R,10 if near else 8,4.9,H,.1,i+5)
    return m
def write(name,levels):
    for m in levels:
        # Winding from the vertex normals: the smooth ones point out of the surface.
        for i in range(0,len(m.I),3):
            a,b,c=[m.V[m.I[i+k]] for k in range(3)];g=cross(sub(b[0],a[0]),sub(c[0],a[0]))
            s=[a[1][k]+b[1][k]+c[1][k] for k in range(3)]
            if sum(g[k]*s[k] for k in range(3))<0:m.I[i+1],m.I[i+2]=m.I[i+2],m.I[i+1]
    H=max(v[0][2] for v in levels[0].V);R=max(math.hypot(v[0][0],v[0][1]) for v in levels[0].V)
    off=24+16*len(levels);out=bytearray();tab=[]
    def pad():
        while (off+len(out))%256:out.append(0)
    for m in levels:
        pad();vo=off+len(out)
        for p,n,u,t in m.V:out.extend(struct.pack('<3f3bx4B',*p,*[max(-127,min(127,round(x*127))) for x in n],max(0,min(255,round(u*255))),255 if t else 0,0,0))
        pad();io=off+len(out);out.extend(struct.pack('<%dH'%len(m.I),*m.I));tab.append((vo,len(m.V),io,len(m.I)))
    f=struct.pack('<4sIIffI',b'IMTR',1,len(levels),H,R,0)+b''.join(struct.pack('<4I',*t) for t in tab)+bytes(out)
    open(os.path.join(OUT,'tree_%s.immtree'%name),'wb').write(f);print(name,len(f),'bytes h %.2f r %.2f'%(H,R),[(t[1],t[3]//3) for t in tab])
write('palm',[palm(1),palm(0)]);write('conifer',[spruce(1),spruce(0)]);write('umbrella_pine',[umbrella(1),umbrella(0)]);write('acacia',[acacia(1),acacia(0)])
