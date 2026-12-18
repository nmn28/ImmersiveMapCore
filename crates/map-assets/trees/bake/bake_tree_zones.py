#!/usr/bin/env python3
# Copyright (c) 2025-2026 Artem Bobkin.
# SPDX-License-Identifier: MIT
"""Writes ../tree_zones.imtz from the biomes of ../../overview/overview.pmtiles,
in the format of ../README.md. Needs nothing but Python, and takes a minute."""
import gzip,hashlib,math,os,struct
HERE=os.path.dirname(os.path.abspath(__file__))
p=os.path.join(HERE,'..','..','overview','overview.pmtiles')
b=open(p,'rb').read()
h=struct.unpack_from('<QQQQQQQQ',b,8);rd,rl,md,ml,ld,ll,td,tl=h
ic,tc=b[97],b[98];minz,maxz=b[100],b[101]
dec=lambda d,c:gzip.decompress(d) if c==2 else d
def vi(b,i):
    r=s=0
    while 1:
        x=b[i];i+=1;r|=(x&127)<<s;s+=7
        if x<128:return r,i
def dir_(d):
    i=0;n,i=vi(d,i);ids=[];l=0
    for _ in range(n):v,i=vi(d,i);l+=v;ids.append(l)
    rs=[];ln=[];of=[]
    for _ in range(n):v,i=vi(d,i);rs.append(v)
    for _ in range(n):v,i=vi(d,i);ln.append(v)
    for k in range(n):
        v,i=vi(d,i);of.append(of[k-1]+ln[k-1] if v==0 and k else v-1)
    return list(zip(ids,rs,ln,of))
root=dir_(dec(b[rd:rd+rl],ic))
def tid(z,x,y):
    acc=(4**z-1)//3;d=0;n=1<<z;s=n//2;tx,ty=x,y
    while s>0:
        rx=1 if tx&s else 0;ry=1 if ty&s else 0
        d+=s*s*((3*rx)^ry)
        if ry==0:
            if rx==1:tx=s-1-tx&(n-1);ty=s-1-ty&(n-1)
            tx,ty=ty,tx
        s//=2
    return acc+d
def tile(z,x,y):
    t=tid(z,x,y);es=root
    for _ in range(4):
        e=None
        for a in es:
            if a[0]<=t:e=a
            else:break
        if e is None:return None
        if e[1]==0:es=dir_(dec(b[ld+e[3]:ld+e[3]+e[2]],ic));continue
        if t<e[0]+e[1]:return dec(b[td+e[3]:td+e[3]+e[2]],tc)
        return None
def msg(b):
    i=0
    while i<len(b):
        t,i=vi(b,i)
        if t&7==0:v,i=vi(b,i)
        elif t&7==2:
            n,i=vi(b,i);v=b[i:i+n];i+=n
        elif t&7==1:v=b[i:i+8];i+=8
        else:v=b[i:i+4];i+=4
        yield t>>3,v
def rings(g):
    q=[];i=0
    while i<len(g):v,i=vi(g,i);q.append(v)
    x=y=0;out=[];c=[];i=0
    while i<len(q):
        k=q[i];i+=1;cmd,n=k&7,k>>3
        if cmd==7:out.append(c);c=[];continue
        for _ in range(n):
            dx,dy=q[i],q[i+1];i+=2;x+=(dx>>1)^-(dx&1);y+=(dy>>1)^-(dy&1)
            if cmd==1:c=[(x,y)]
            else:c.append((x,y))
    return out
Z=maxz;N=1<<11;C=N>>Z
BROAD,PALM,TROPIC,CONIFER,PINE,ACACIA=range(6)
def zone(b,y):
    lat=abs(math.degrees(math.atan(math.sinh(math.pi*(1-2*(y+.5)/N)))))
    if b in(13,9):return PALM if lat<37 else BROAD
    return {14:PALM,1:TROPIC,2:TROPIC,3:TROPIC,7:ACACIA,12:PINE,5:CONIFER,6:CONIFER,10:CONIFER,11:CONIFER}.get(b,BROAD)
g=[bytearray(N) for _ in range(N)]
def fill():
    for ty in range(1<<Z):
        for tx in range(1<<Z):
            d=tile(Z,tx,ty)
            if not d:continue
            for f,l in msg(d):
                if f!=3:continue
                L=list(msg(l))
                if [v for a,v in L if a==1][0]!=b'biome':continue
                ext=([v for a,v in L if a==5] or [4096])[0];ks=[v.decode() for a,v in L if a==3];vs=[list(msg(v))[0][1] for a,v in L if a==4]
                for a,v in L:
                    if a!=2:continue
                    F=dict(msg(v));q=[];i=0;t=F.get(2,b'')
                    while i<len(t):w,i=vi(t,i);q.append(w)
                    tags={ks[k]:vs[u] for k,u in zip(q[::2],q[1::2])}
                    if 'biome' not in tags:continue
                    b=tags['biome'];b=int(b) if not isinstance(b,(bytes,bytearray)) else int(b.decode())
                    rs=rings(F[4])
                    for cy in range(C):
                        py=(cy+.5)*ext/C;xs=[]
                        for r in rs:
                            j=len(r)-1
                            for i in range(len(r)):
                                (x1,y1),(x2,y2)=r[i],r[j];j=i
                                if (y1>py)!=(y2>py):xs.append((x2-x1)*(py-y1)/(y2-y1)+x1)
                        xs.sort()
                        for x0,x1 in zip(xs[::2],xs[1::2]):
                            for cx in range(max(0,math.ceil(x0*C/ext-.5)),min(C,math.ceil(x1*C/ext-.5))):g[ty*C+cy][tx*C+cx]=b
fill()
land=sum(1 for r in g for c in r if c)
# the coast and the islands: an empty cell takes a neighbour's biome, twelve cells out
front=[(x,y) for y in range(N) for x in range(N) if g[y][x]]
for step in range(12):
    nxt=[]
    for x,y in front:
        for dx,dy in((1,0),(-1,0),(0,1),(0,-1)):
            X,Y=(x+dx)%N,y+dy
            if 0<=Y<N and not g[Y][X]:g[Y][X]=g[y][x];nxt.append((X,Y))
    front=nxt
rows=[];runs=bytearray();n=0;starts=[0]
for y in range(N):
    z=[zone(b,y) if b else BROAD for b in g[y]];x=0
    while x<N:
        e=x
        while e<N and z[e]==z[x]:e+=1
        runs+=struct.pack('<HH',e,z[x]);n+=1;x=e
    starts.append(n)
f=struct.pack('<4sIII',b'IMTZ',1,11,n)+struct.pack('<%dI'%(N+1),*starts)+bytes(runs)
open(os.path.join(HERE,'..','tree_zones.imtz'),'wb').write(f);print(len(f),'bytes',n,'runs',land,'land cells',hashlib.sha256(f).hexdigest())
