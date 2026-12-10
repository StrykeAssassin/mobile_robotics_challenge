#!/usr/bin/env python3
"""Checks tools/answer_redo.py on simulated card reads: the 11 slot cards, random views, the car's pose off by
0-0.9 m and 0-8 deg. Compares the car-like answer (depth positions, snap 0.8 m), the rays file and the
hybrid. python3 tools/answer_redo_sim.py (about a minute)."""
import os, sys, math, csv, random, numpy as np
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import answer_redo as AR, slot_review as SR
from sar_mission.core.course import load_course
from sar_mission.core.geometry import ArenaFrame
from sar_mission.core.answer_fix import snap_to_piece, clamp_to_court
course=load_course(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'config', 'course_squash.yaml')); size=tuple(course['arena_size'])
arena=ArenaFrame(course['starts']['SE'], course['arena_size'], zone=course['zone_size'])
CL=['SAFE','INJURED','HOSTAGE','THREAT']
cards=[]
for i,r in enumerate(csv.DictReader(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'config', 'slot_cards_1211.csv')))):
    jx,jy=float(r['judges_x_cm']),float(r['judges_y_cm']); ax,ay=AR.arena_xy(jx,jy,size)
    pc=course['obstacles'][int(r['piece'].strip('#'))-1] if r['piece'].strip('#').isdigit() else None
    cards.append(dict(L=r['letter'],cls=CL[i%4],ax=ax,ay=ay,jx=jx,jy=jy,pc=pc))
segs=[]
for i,p in enumerate(course['obstacles']):
    for j,sg in enumerate(AR.piece_faces(p)): segs.append(((i,j),sg))
def inside_piece(x,y):
    return any(AR.snap_to_piece if False else 0 for _ in [0]) 
from sar_mission.core.answer_fix import piece_outline_point
def free(x,y):
    return all(piece_outline_point(x,y,p)[1]>0.3 for p in course['obstacles'])
def run(drift, yawdeg, seed, nposes=400):
    rng=random.Random(seed)
    th=rng.uniform(0,2*math.pi); off=(drift*math.cos(th),drift*math.sin(th)); dyaw=math.radians(rng.choice([-1,1])*yawdeg)
    reads=[];od=[];track={}
    t=0
    for k in range(nposes):
        while True:
            x=rng.uniform(0.4,size[0]-0.4); y=rng.uniform(0.4,size[1]-0.4)
            if free(x,y): break
        yaw=rng.uniform(-math.pi,math.pi)
        # estimated pose (arena) = true + error ; convert to start frame
        ex,ey=x+off[0],y+off[1]; eyaw=yaw+dyaw
        ox,oy=arena.to_odom(ex,ey); oyaw=arena.yaw_to_odom(eyaw)
        for c in cards:
            dx,dy=c['ax']-x,c['ay']-y; d=math.hypot(dx,dy)
            if d>3.5 or d<0.5: continue
            rel=math.atan2(dy,dx)-yaw; rel=math.atan2(math.sin(rel),math.cos(rel))
            if abs(rel)>math.radians(50): continue
            # facing: card normal = from piece centre to card
            nx,ny=c['ax']-c['pc']['x'],c['ay']-c['pc']['y']; nn=math.hypot(nx,ny); nx,ny=nx/nn,ny/nn
            if -(dx*nx+dy*ny)/d < 0.5: continue
            h=AR.ray_hit(x,y,math.atan2(dy,dx),segs)
            if h is None or h[0]<d-0.08: continue   # occluded
            if rng.random()>0.35: continue          # not every view is read
            t+=0.1
            u=AR.CX-AR.FX*math.tan(rel+math.radians(rng.gauss(0,1)))
            hh=AR.CARD_FH/d*rng.uniform(0.75,1.3)
            cls=c['cls'] if rng.random()<0.9 else rng.choice(CL)
            pr={k2:(0.9 if k2==cls else 0.03) for k2 in CL}
            reads.append((t,[u-10,100,u+10,100+hh],pr)); od.append((t,ox,oy,oyaw))
            # car-like depth estimate: true relative vector applied to the estimated pose
            px=ex+d*math.cos(eyaw+rel)+rng.gauss(0,0.08); py=ey+d*math.sin(eyaw+rel)+rng.gauss(0,0.08)
            track.setdefault(c['L'],[]).append((px,py,cls))
    od=np.array(od)
    lines=AR.place_reads(reads,od,arena,course,size,log=lambda s:None)
    rays=[(l['cls'],)+l['xy'] for l in lines][:12]
    truth=[(c['L'],c['cls'],c['jx'],c['jy']) for c in cards]
    car=[]
    for L,v in track.items():
        mx=np.mean([a[0] for a in v]); my=np.mean([a[1] for a in v]); cls=max(CL,key=lambda q:sum(a[2]==q for a in v))
        car.append((cls,mx,my))
    out={}
    for name,snap in (('raw',None),('snap80',0.8)):
        L=[]
        for cls,mx,my in car:
            if snap: (mx,my),_=snap_to_piece(mx,my,course['obstacles'],snap)
            mx,my=clamp_to_court(mx,my,*size); L.append((cls,)+AR.judges(mx,my,size))
        out[name]=L
    out['rays']=rays
    for R,minw in ((0.8,0.0),(1.0,0.0),(1.0,1.5),(1.3,1.5)):
        H=[]; used=set()
        for cls,x,y in out['snap80']:
            best=None
            for i,l in enumerate(lines):
                if i in used or l['cls']!=cls or l['w']<minw: continue
                d=math.hypot(l['xy'][0]-x,l['xy'][1]-y)
                if d<R*100 and (best is None or d<best[0]): best=(d,i)
            if best: used.add(best[1]); H.append((cls,)+lines[best[1]]['xy'])
            else: H.append((cls,x,y))
        out['hyb%.1f/%.1f'%(R,minw)]=H
    res={}
    for k,L in out.items():
        pairs,extra,missed=SR.match(L,truth,gate=150)
        errs=[d for _,_,d in pairs]
        res[k]=(sum(e<30 for e in errs), sum(e<60 for e in errs), len(pairs), len(extra))
    return res
for drift,yd in [(0,0),(0.2,2),(0.4,4),(0.6,6),(0.9,8)]:
    agg={}
    for s in range(8):
        r=run(drift,yd,s)
        for k,v in r.items(): agg.setdefault(k,[]).append(v)
    print('drift %.1f m, yaw %d deg:'%(drift,yd)); print('\n'.join('   '+'%s <30cm %.1f <60cm %.1f matched %.1f extra %.1f'%(k,*np.mean(v,axis=0)) for k,v in agg.items()))
