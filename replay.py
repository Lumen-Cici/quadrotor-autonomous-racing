"""赛后录制器。只读裁判记录，不参与飞行决策。
python replay.py --author "姓名  学号" --notes notes.json --output video.mp4
python replay.py --run T1 --output flight.mp4
"""
from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import subprocess
from pathlib import Path
from functools import lru_cache

import imageio_ffmpeg
import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from arena import model_xml

W,H,FPS=1280,720,25
VW,VH=868,504
INK="#0c1b2c"
CARD="#142a41"
CARD2="#1c354e"
BG="#f1f6fa"
TEXT="#f8fbff"
MUTED="#afc3d7"
ACC="#66e3d2"
ORNG="#ffc66b"
BLUE="#9bcaff"
FAIL="#ffa880"
JADE="#005b54"
DEEP="#0a253a"
LIME="#bfff57"
RED="#eb7359"
IDENTITY=np.eye(3).ravel()
ZERO=np.zeros(3)
PI=np.pi
F=48/math.tan(math.radians(30))

@lru_cache(maxsize=80)
def font(size,strong=False,num=False):
    windir=Path(os.environ.get("WINDIR","C:/Windows"))/"Fonts"
    normal=[os.environ.get("RACE_FONT"),windir/("msyhbd.ttc" if strong else "msyh.ttc"),
            "/System/Library/Fonts/PingFang.ttc",
            "/usr/share/fonts/opentype/noto/NotoSansCJK-"+("Bold" if strong else "Regular")+".ttc",
            "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",windir/"simhei.ttf"]
    numeric=[windir/"bahnschrift.ttf","/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"]
    for p in (numeric if num else [])+normal:
        if p and Path(p).is_file():
            return ImageFont.truetype(str(p), size)
    raise SystemExit("未找到中文字体，请设置 RACE_FONT 为可用的中文字体文件全路径。")

@lru_cache(maxsize=4096)
def glyphs(txt,size,c,b,num,a,maxw):
    fn=font(size,b,num)
    if maxw:
        while size>11 and fn.getlength(txt)>maxw:
            size-=1
            fn=font(size,b,num)
    l,u,r,v=fn.getbbox(txt,anchor=a)
    img=Image.new("RGBA",(max(1,r-l+2),max(1,v-u+2)))
    ImageDraw.Draw(img).text((-l+1,-u+1),txt,font=fn,fill=c,anchor=a)
    return img,l-1,u-1

def tx(d,p,s,size=20,c=TEXT,b=False,num=False,a="lm",maxw=None):
    txt=str(s)
    if not txt:return
    img,x,y=glyphs(txt,size,c,b,num,a,maxw)
    d.bitmap((int(p[0])+x,int(p[1])+y),img,fill=c)

@lru_cache(maxsize=128)
def wrap(s,w,size,b):
    fn=font(size,b)
    import re
    lines=[]
    current=""
    for ch in re.findall(r"\n|[A-Za-z]*[0-9]+(?:[./][0-9]+)*(?: (?:m/s|m|cm|s|ms))?|[A-Za-z]+|.",str(s)):
        if ch=="\n" or (current and fn.getlength(current+ch)>w):
            if ch in "，。、）" and current:current,ch=current[:-1],current[-1:]+ch
            if current.endswith("（"):current,ch=current[:-1],current[-1:]+ch
            lines.append(current.strip())
            current=""
        if ch!="\n":current+=ch
    if current:lines.append(current.strip())
    return lines

def block(d,xy,s,w,size=19,c=TEXT,b=False,dy=None):
    x,y=xy; dy=dy or size+10
    for line in wrap(s,w,size,b):
        tx(d,(x,y),line,size,c,b)
        y+=dy
    return y

def panel(d,xy,c=CARD,r=8):
    d.rounded_rectangle(xy,radius=r,fill=c)

def status(x):
    return {"finish":"完赛","collision":"碰撞","wrong_way":"逆穿","wrong_order":"错门","out_of_order":"错门",
            "timeout":"超时","miss":"漏门","ground":"触地","contact":"碰撞"}.get(str(x),str(x))

def normalize(v):
    return v/max(np.linalg.norm(v),1e-9)

def frame_axes(n):
    t=normalize(np.array([-n[1],n[0],0.]))
    return t,np.cross(n,t)

def direction(g):
    y,e=np.radians(g[3:5])
    return np.array([math.cos(e)*math.cos(y),math.cos(e)*math.sin(y),math.sin(e)])

def knots(values,times,query):
    return np.column_stack([np.interp(query,times,col) for col in values.T])

def clipline(pa,pb,w,h):
    """矩形窗口裁线，防止针孔投影超出显示范围。"""
    p=np.asarray(pa,dtype=float); q=np.asarray(pb,dtype=float)
    v=q-p
    u0,u1=0,1
    for i,extent in enumerate([w,h]):
        if abs(v[i])<1e-10:
            if p[i]<0 or p[i]>extent:return
            continue
        a,b=-p[i]/v[i],(extent-p[i])/v[i]
        if b<a:a,b=b,a
        u0=max(a,u0);u1=min(b,u1)
    if u1<=u0:return
    return tuple(p+v*u0),tuple(p+v*u1)

class Flight:
    def __init__(self,root,row):
        self.row=row
        self.name=row["name"]
        with np.load(root/"trajectories"/(self.name+".npz"), allow_pickle=False) as x:
            for k in x.files:
                setattr(self,k,x[k])
        self.tmax=float(row["time_s"])
        self.n=len(self.gates)
        self.p2=self.n==16
        self.target=np.clip(np.asarray(self.target,dtype=int),0,self.n-1)
        self.pos=self.qpos[:,:3]
        self.speeds=np.linalg.norm(np.gradient(self.pos,axis=0)/np.maximum(np.gradient(self.time)[:,None],.001),axis=1)
        if hasattr(self,"velocity"):self.speeds=np.linalg.norm(self.velocity,axis=1)
        self.err=np.linalg.norm(self.pos-self.ref,axis=1)
        self.height=self.pos[:,2]
        self.azimuth=self.smooth_yaw()
        self.graph=None
        self._model=None
        self._data=None

    def smooth_yaw(self):
        t=self.time
        dp=knots(self.pos,t,t+.68)-knots(self.pos,t,t-.31)
        a=np.unwrap(np.arctan2(dp[:,1],dp[:,0]))
        k=np.hanning(35); k/=k.sum()
        return np.rad2deg(np.convolve(np.pad(a,(17,17),mode="edge"),k,mode="valid"))

    def index(self,t):
        return min(len(self.time)-1,int(np.searchsorted(self.time,t)))

    def phy(self):
        if self._model is None:
            self._model=mj.MjModel.from_xml_string(model_xml(self.gates))
            self._model.vis.global_.offwidth=VW
            self._model.vis.global_.offheight=VH
            self._model.vis.quality.offsamples=2
            self._model.vis.quality.numslices=13
            self._model.vis.quality.numstacks=8
            self._data=mj.MjData(self._model)
        return self._model,self._data

    def sample(self,t):
        i=self.index(t)
        j=max(0,i-1)
        w=float(np.clip((t-self.time[j])/max(1e-6,self.time[i]-self.time[j]),0,1))
        q0,q1=self.qpos[j],self.qpos[i].copy()
        if t>self.time[-1] and hasattr(self,"final_qpos"):
            q0,q1=self.qpos[-1],self.final_qpos.copy()
            w=float(np.clip((t-self.time[-1])/max(1e-6,self.tmax-self.time[-1]),0,1))
        if q0[3:]@q1[3:]<0:q1[3:]*=-1
        state=(1-w)*q0+w*q1
        state[3:]=normalize(state[3:])
        return state,i

    def section(self,gate,pre,post):
        where=np.flatnonzero(self.target==gate-1)
        end0=self.time[where[-1]] if len(where) else self.tmax*.60
        return max(0.,end0-pre),min(self.tmax,end0+post)

class Viewer:
    """复用同一场景的 OpenGL 上下文，只在切换场次时重建。"""
    def __init__(self):
        self.owner=None
        self.r=None
    def close(self):
        if self.r is not None:
            self.r.close()
            self.r=None
            self.owner=None

    def render(self,fl,t,overview=None,side=None):
        m,data=fl.phy()
        if self.owner is not fl:
            self.close()
            self.r=mj.Renderer(m,height=VH,width=VW,max_geom=2500)
            self.owner=fl
        state,i=fl.sample(t)
        data.qpos[:7]=state
        mj.mj_forward(m,data)
        cam=mj.MjvCamera()
        mj.mjv_defaultCamera(cam)
        cam.type=mj.mjtCamera.mjCAMERA_FREE
        a=fl.azimuth[i]
        pt=state[:3].copy()
        if overview is not None:
            bounds=np.vstack((fl.gates[:,:3],fl.pos))
            cam.lookat[:]=(bounds.max(0)+bounds.min(0))/2
            cam.distance=np.ptp(bounds[:,0])*(1.2 if fl.p2 else .88)
            cam.elevation=-36 if fl.p2 else -42
            cam.azimuth=float(overview)
        elif side is not None:
            target=fl.gates[side-1,:3]
            cam.lookat[:]=pt*.45+target*.55
            cam.distance=6.4
            cam.elevation=-16
            cam.azimuth=float(fl.gates[side-1,3]+58)
        else:
            v=np.array([math.cos(np.radians(a)),math.sin(np.radians(a)),0])
            cam.lookat[:]=pt+v*.60
            cam.lookat[2]+=.08
            cam.distance=4.4
            cam.elevation=-20
            cam.azimuth=a
        self.r.update_scene(data,camera=cam)
        sc=self.r.scene
        sc.flags[mj.mjtRndFlag.mjRND_SHADOW]=0
        sc.flags[mj.mjtRndFlag.mjRND_REFLECTION]=0
        sc.flags[mj.mjtRndFlag.mjRND_FOG]=0
        def line(points,color,size,skip=False):
            rgba=np.array(color,dtype='f')
            typ=mj.mjtGeom.mjGEOM_CAPSULE
            for k,(p,q) in enumerate(zip(points,points[1:])):
                if skip and k%2:continue
                if sc.ngeom>=sc.maxgeom:break
                if not np.isfinite(p[0]+q[0]) or (p==q).all():continue
                geom=sc.geoms[sc.ngeom]
                mj.mjv_initGeom(geom,typ,ZERO,ZERO,IDENTITY,rgba)
                mj.mjv_connector(geom,typ,size,p,q)
                sc.ngeom+=1
        if overview is not None:
            line(fl.pos[:i+1:6],[.05,.58,.48,1],.061)
        else:
            line(np.vstack([fl.pos[max(0,i-100):max(i-1,0):4],pt]),[.1,.61,.5,1],.018)
            if len(fl.plan)>i and np.isfinite(fl.plan[i]).all():
                line(fl.plan[i],[.83,.27,.09,1],.023,True)
        return Image.fromarray(self.r.render())

# 近处亮、远处暗，视野外无回波为深蓝色。
def depth_view(fl,t):
    if len(fl.depth_t)==0:return Image.new("RGB",(340,204),DEEP),None
    k=max(0,int(np.searchsorted(fl.depth_t,t+1e-7,side="right"))-1)
    i=fl.index(fl.depth_t[k])
    j=fl.target[i]
    raw=fl.depth[k].astype(float)
    u=np.clip(np.nan_to_num(raw,nan=20.,neginf=20.),0,20)
    bins=[0,1,3,5,8,12,20]
    ramp=np.array([[255,255,246],[192,220,255],[111,172,223],[72,126,185],[48,83,124],[30,55,85],[10,25,43]])
    img=np.stack([np.interp(u,bins,col) for col in ramp.T],axis=-1).astype("uint8")
    im=Image.fromarray(img).resize((340,204),Image.Resampling.NEAREST)
    d=ImageDraw.Draw(im)
    def project(world):
        x,y,negz=(world-fl.cam_pos[k])@fl.cam[k]
        if -negz<.03:return None
        return np.array([(80-F*x/negz)*340/160,(48+F*y/negz)*204/96])
    def box(c,n,col,dash):
        if not np.isfinite(c).all() or np.linalg.norm(n)<.5:return
        tangent,up=frame_axes(n)
        pts=[project(c+h*tangent+v*.9*up) for h,v in [(-1,1),(1,1),(1,-1),(-1,-1),(-1,1)]]
        for a,b in zip(pts,pts[1:]):
            if a is None or b is None:continue
            pair=clipline(a,b,338,202)
            if not pair:continue
            ar,br=np.array(pair)
            if dash:
                count=max(2,int(np.linalg.norm(br-ar)/7))
                marks=np.linspace(ar,br,count+1)
                for p,q in zip(marks[::2],marks[1::2]):d.line([tuple(p),tuple(q)],fill=col,width=2)
            else:d.line(pair,fill=col,width=2)
        p=project(c)
        if p is not None and 0<p[0]<340 and 0<p[1]<204:
            x,y=p
            if dash:d.ellipse((x-3,y-3,x+3,y+3),outline=col,width=2)
            else:
                d.line((x-6,y,x+6,y),fill=col,width=2)
                d.line((x,y-6,x,y+6),fill=col,width=2)
    ng=fl.nominal[j]
    box(ng[:3],direction(ng),ORNG,True)
    box(fl.estimate[i],fl.normal[i],LIME,False)
    return im,k



def mini_map(im,fl,i,box):
    """顶视图表现已经飞过的真实轨迹和实时规划的局部路线。"""
    x,y,w,h=box
    bounds=np.vstack((fl.gates[:,:2],fl.pos[:,:2]))
    scale=min((w-24)/np.ptp(bounds[:,0]).clip(.001),(h-20)/np.ptp(bounds[:,1]).clip(.001))
    center=(bounds.min(0)+bounds.max(0))/2
    def map2(pts):
        return (np.asarray(pts)[...,:2]-center)*[scale,-scale]+[w*.5,h*.5]
    if fl.graph is None or fl.graph.size!=(w,h):
        base=Image.new("RGB",(w,h),CARD2)
        b=ImageDraw.Draw(base)
        for x0 in range(20,w,30): b.line((x0,0,x0,h),fill="#28435f",width=1)
        for y0 in range(20,h,30): b.line((0,y0,w,y0),fill="#28435f",width=1)
        for gate in fl.gates:
            c=map2(gate)
            t=frame_axes(direction(gate))[0][:2]*[scale,-scale]
            b.line([tuple(c-t),tuple(c+t)],fill=MUTED,width=3)
        fl.graph=base
    mp=fl.graph.copy()
    b=ImageDraw.Draw(mp)
    path=map2(fl.pos[:i+1:max(1,i//290)])
    if len(path)>1:b.line(list(map(tuple,path)),fill=ACC,width=2,joint="curve")
    if len(fl.plan)>i and np.isfinite(fl.plan[i]).all():
        b.line(list(map(tuple,map2(fl.plan[i]))),fill=ORNG,width=2)
    gx,gy=map2(fl.gates[fl.target[i]])
    px,py=map2(fl.pos[i])
    b.ellipse((gx-6,gy-6,gx+6,gy+6),outline=ORNG,width=2)
    b.ellipse((px-4,py-4,px+4,py+4),fill=TEXT)
    im.paste(mp,(x,y))

def chart(d,fl,i,box):
    x,y,w,h=box
    n=len(fl.time)
    for q in [0,.5,1]:
        v=y+(1-q)*h
        d.line((x,v,x+w,v),fill="#36516b",width=1)
    lim=max(1.,math.ceil(max(fl.speeds.max(),fl.height.max())))
    for col,var in [(ACC,fl.speeds),(ORNG,fl.height)]:
        xx=x+fl.time[:i+1]/fl.tmax*w
        yy=y+h-np.clip(var[:i+1],0,lim)/lim*h
        if len(xx)>1:
            d.line(list(zip(xx[::3],yy[::3])),fill=col,width=2)
        d.ellipse((xx[-1]-3,yy[-1]-3,xx[-1]+3,yy[-1]+3),fill=col)
    tx(d,(x-6,y),int(lim),15,MUTED,False,True,"rm")
    tx(d,(x-6,y+h),0,15,MUTED,False,True,"rm")
    tx(d,(x,y+h+17),"0 s",15,MUTED,False,True)
    tx(d,(x+w,y+h+17),f"{fl.tmax:.2f} s",15,MUTED,False,True,"rm")

def time_text(x):
    return "—" if x is None else f"{float(x):.3f} s"

def header(d,project,author,label,tag):
    x=22
    panel(d,(x,17,x+57,55),ACC,5)
    tx(d,(x+28,36),project,24,INK,True,True,"mm")
    tx(d,(94,36),"计算机控制技术",22,TEXT,True)
    d.line((269,24,269,49),fill="#52637a",width=2)
    tx(d,(291,36),label,24,TEXT,True,maxw=525)
    tx(d,(1255,36),author,19,MUTED,False,False,"rm",420)

def strip(d,fl,i,done=False):
    n=fl.n
    a=fl.target[i]
    passed=fl.row["passed"] if done else a
    x=22
    y=604
    step=(1236+5)/n
    for j in range(n):
        c=ACC if j<passed else (ORNG if not done else FAIL) if j==a else CARD2
        left=round(x+step*j); right=round(x+step*(j+1))-5
        panel(d,(left,y,right,y+28),c,4)
        tx(d,((left+right)//2,y+14),f"G{j+1:02d}",17,INK if c!=CARD2 else MUTED,False,True,"mm")

def fmtfloat(n,d=2):
    return f"{float(n):.{d}f}" if np.isfinite(n) else "—"

def dashboard(plot,fl,t,desc,author="",notes=None,done=False):
    """将统计量与比赛画面放在同一时刻，触线时间始终取自裁判。"""
    i=fl.index(t)
    j=fl.target[i]
    im=Image.new("RGB",(W,H),INK)
    d=ImageDraw.Draw(im)
    header(d,"P2" if fl.p2 else "P1",author,desc,"")
    im.paste(plot,(22,76))
    panel(d,(35,89,236,124),INK,5)
    tx(d,(47,106),f"{fl.name}   {min(t,fl.tmax):06.3f} s",22,TEXT,False,True,"lm",180)
    panel(d,(35,533,329,567),INK,5)
    d.line((50,550,84,550),fill=ACC,width=4)
    tx(d,(92,550),"已飞轨迹",16)
    for x in [184,199,214]:d.line((x,550,x+7,550),fill="#fc865d",width=4)
    tx(d,(229,550),"所选规划",16)
    panel(d,(908,76,1258,580),CARD,8)
    if fl.p2:
        tx(d,(922,100),"机载深度",18,TEXT,True)
        tx(d,(1245,100),"160 × 96   /   10 Hz",17,MUTED,False,True,"rm")
        depth,k=depth_view(fl,t)
        im.paste(depth,(913,122))
        tx(d,(922,350),"○  粗地图门心",16,ORNG)
        tx(d,(1087,350),"＋  估计门心",16,LIME)
    else:
        tx(d,(926,101),"赛道俯视图",18,TEXT,True)
        tx(d,(1241,101),"Control   /   50 Hz",17,MUTED,False,True,"rm")
        mini_map(im,fl,i,(914,125,338,184))
        tx(d,(926,337),"●  机体",16,TEXT)
        tx(d,(1030,337),"○  目标门",16,ORNG)
        tx(d,(1241,337),"俯视投影",16,MUTED,False,False,"rm")
    d.line((925,373,1241,373),fill="#405871")
    if notes:
        tx(d,(925,406),notes[0],23,ACC,True,maxw=315)
        block(d,(925,446),notes[1],313,18,TEXT,False,27)
    elif fl.p2:
        center=fl.estimate[i]
        nd=np.linalg.norm(fl.nominal[j,:3]-center)
        esterr=np.linalg.norm(fl.gates[j,:3]-center)
        ch=int(fl.choice[i]) if np.isfinite(fl.choice[i]) else -1
        tx(d,(925,405),"当前目标",18,MUTED)
        tx(d,(1241,405),f"G{j+1:02d}",23,TEXT,False,True,"rm")
        tx(d,(925,450),"相对粗地图的修正量",18,MUTED)
        tx(d,(1241,450),f"{fmtfloat(nd)} m",22,ORNG,False,True,"rm")
        tx(d,(925,495),"门心误差 · 赛后计算",18,MUTED)
        tx(d,(1241,495),f"{fmtfloat(esterr)} m",22,ACC,False,True,"rm")
        tx(d,(925,540),"所选候选编号",18,MUTED)
        tx(d,(1241,540),f"#{ch+1:02d}" if ch>=0 else "—",23,TEXT,False,True,"rm")
    else:
        tx(d,(926,403),"速度  m/s",17,ACC)
        tx(d,(1241,403),"高度  m",17,ORNG,False,False,"rm")
        chart(d,fl,i,(956,435,280,103))
    strip(d,fl,i,done)
    fields=[(22,"已通过",f"{fl.row['passed'] if done else j} / {fl.n}"),
            (217,"仿真用时",f"{min(t,fl.tmax):.3f} s"),
            (432,"飞行速度",f"{fl.speeds[i]:.2f} m/s"),
            (662,"飞行高度",f"{fl.height[i]:.2f} m"),
            (867,"位置跟踪误差",f"{fmtfloat(fl.err[i])} m")]
    for x,label,value in fields:
        tx(d,(x,655),label,16,MUTED)
        tx(d,(x,688),value,28,TEXT,False,True)
    tx(d,(1255,655),"裁判记录",16,MUTED,False,False,"rm")
    tx(d,(1255,688),status(fl.row["status"]) if done else f"目标 G{j+1:02d}",22,
       (ACC if fl.row["status"]=="finish" else FAIL) if done else ORNG,True,False,"rm",150)
    if done:
        good=fl.row["status"]=="finish"
        val=status(fl.row["status"])+"   "+time_text(fl.tmax)
        panel(d,(604,89,877,132),ACC if good else ORNG,5)
        tx(d,(740,110),val,22,INK,True,False,"mm",240)
    return im

def cover(plot,fl,s,author,method):
    im=Image.new("RGB",(W,H),INK)
    d=ImageDraw.Draw(im)
    im.paste(plot,(22,164))
    header(d,s["project"],author,"Quadrotor Racing   /   四旋翼自主竞速","")
    title="基于深度视觉与神经网络的四旋翼无人机自主竞速" if fl.p2 else "四旋翼无人机离散状态估计、轨迹规划与最优控制"
    tx(d,(22,109),title,37,TEXT,True,maxw=1226)
    panel(d,(908,164,1258,668),CARD)
    tx(d,(929,202),"实验方法",21,ACC,True)
    block(d,(929,246),method,303,20,TEXT,False,33)
    d.line((930,367,1236,367),fill="#37516b")
    tx(d,(929,403),"仿真赛道",17,MUTED)
    tx(d,(929,446),f"{fl.n} 道"+("矩形门  /  粗地图" if fl.p2 else "圆环  /  精确地图"),23,TEXT,True)
    tx(d,(929,504),"统一测试",17,MUTED)
    tx(d,(929,548),"3 场计时   +   10 场可靠性",22,TEXT,True)
    tx(d,(929,620),"MuJoCo   /   250 Hz",23,ORNG,False,True)
    tx(d,(22,695),"绿色曲线为赛后根据机体位置绘制的实际航迹。",16,MUTED)
    tx(d,(1257,695),"场次   "+fl.name,17,MUTED,False,False,"rm")
    return im

def summary_panel(s,author):
    im=Image.new("RGB",(W,H),INK)
    d=ImageDraw.Draw(im)
    header(d,s["project"],author,"正式比赛记录","")
    rows=s["runs"]
    n=16 if s["project"]=="P2" else 12
    cols=[42,144,264,385,547]
    panel(d,(22,78,745,657),CARD)
    for x,col in zip(cols,["场次","状态","通过","仿真用时","场次编号"]):tx(d,(x,102),col,17,MUTED,True)
    for index,row in enumerate(rows):
        y=145+39*index
        good=row["status"]=="finish"
        best=good and row["name"].startswith("T") and row["time_s"]==s.get("best_s")
        if index%2==0 or best:panel(d,(28,y-18,739,y+18),JADE if best else CARD2,3)
        tx(d,(cols[0],y),row["name"],20,TEXT,False,True)
        tx(d,(cols[1],y),status(row["status"]),18,ACC if good else FAIL,True,False,"lm",109)
        tx(d,(cols[2],y),f'{row["passed"]} / {n}',18,TEXT,False,True)
        tx(d,(cols[3],y),f'{row["time_s"]:.6f} s',18,TEXT if good else MUTED,False,True)
        tx(d,(cols[4],y),row.get("id",""),17,MUTED,False,True,"lm",176)
    panel(d,(763,78,1258,657),CARD)
    for y,lab,txt in [
        (120,"标准赛  /  完赛场数",f'{s["standard_successes"]} / 3'),
        (300,"变化赛  /  完赛场数",f'{s["successes"]} / 10'),
        (480,"标准赛  /  最快有效时间",time_text(s.get("best_s")))]:
        tx(d,(789,y),lab,20,MUTED,True)
        tx(d,(789,y+71),txt,46,ACC if y==480 else TEXT,False,True)
        if y < 480:d.line((790,y+141,1232,y+141),fill="#45607c")
    tx(d,(22,689),"绿色为最快有效标准场。未完赛场次显示终止时刻。",17,MUTED)
    tx(d,(1257,689),"批次编号   "+str(s["run_id"]),21,ORNG,True,False,"rm",850)
    return im


@lru_cache(maxsize=4)
def training_panel(csvpath):
    """读取本地训练记录，画出每轮训练与验证损失，纵轴从零开始。"""
    if not csvpath.is_file():return None
    import csv
    try:
        with csvpath.open(encoding="utf-8-sig",newline="") as f:
            rows=list(csv.DictReader(f))
        curves=np.array([[float(r[k]) for k in ("epoch","train_loss","val_loss")] for r in rows])
        if len(curves)<2 or not np.isfinite(curves).all():return None
    except (ValueError,KeyError,UnicodeDecodeError):
        return None
    top=float(np.max(curves[:,1:]))*1.08
    if top<1e-8 or np.ptp(curves[:,0])<=0:return None
    scale=np.ptp(curves[:,0])
    img=Image.new("RGB",(336,206),INK)
    d=ImageDraw.Draw(img)
    tx(d,(15,24),"逐轮损失",17,TEXT,True)
    tx(d,(176,24),"训练",16,ACC)
    tx(d,(251,24),"验证",16,ORNG)
    xx=52+(curves[:,0]-curves[0,0])/scale*262
    yy=lambda z:164-117*np.clip(z/top,0,1)
    for r in [0,.5,1]:
        y=yy(r*top)
        d.line((52,y,314,y),fill="#334b62")
        tx(d,(45,y),f"{r*top:.2f}",14,MUTED,False,True,"rm")
    for j,c in [(1,ACC),(2,ORNG)]:
        d.line(list(zip(xx,yy(curves[:,j]))),fill=c,width=2)
    k=np.argmin(curves[:,2])
    px,py=xx[k],yy(curves[k,2])
    d.ellipse((px-4,py-4,px+4,py+4),fill=TEXT)
    tx(d,(52,185),int(curves[0,0]),14,MUTED,False,True)
    tx(d,(314,185),int(curves[-1,0]),14,MUTED,False,True,"rm")
    tx(d,(175,185),f"验证最低  ·  第 {int(curves[k,0])} 轮",14,TEXT,False,False,"mm")
    return img

def load_result(root):
    s=json.loads((root/"summary.json").read_text(encoding="utf-8-sig"))
    if s.get("project")!="P1" or not s.get("runs"):
        raise SystemExit("请使用本作业的有效记录。")
    if s.get("batch")=="official":
        from run import statistics
        fields=statistics(s["project"],s["runs"])
        if len(s["runs"])!=13 or any(k not in s or s[k]!=v for k,v in fields.items()):
            raise SystemExit("正式记录不一致，请重新运行整批。")
    return s

def script(s,notes,only):
    rows=s["runs"]
    if only:
        pick=next((r for r in rows if r["name"]==only),None)
        if not pick:raise SystemExit("未找到场次 "+only)
        return [("full",pick,math.ceil(pick["time_s"]*FPS)+FPS,"单场回放   /   正常速度",None)]
    if len(rows)!=13:
        return [("full",r,math.ceil(r["time_s"]*FPS)+FPS,"练习回放   /   正常速度",None) for r in rows]
    candidates=[r for r in rows if str(r["name"]).startswith("T") and r["status"]=="finish"]
    ref=min(candidates,key=lambda x:x["time_s"]) if candidates else max(rows,key=lambda x:x["passed"])
    plan=[("intro",ref,14*FPS,"",None)]
    for idx,item in enumerate(notes.get("questions",[])):
        plan.append(("question",ref,16*FPS,f"仿真实验   /   {idx+1:02d}",item))
    for k,r in enumerate(rows):
        label="标准赛" if k<3 else "变化赛"
        speed=float(r["time_s"])/5
        plan.append(("race",r,6*FPS,f"{label}   {k+1:02d} / 13     ×{speed:.2f}",None))
    caption="标准赛最快有效飞行" if candidates else "最远通过场次"
    plan.append(("full",ref,math.ceil(ref["time_s"]*FPS)+FPS,caption+"   /   正常速度",None))
    for k,item in enumerate(notes.get("review",[])):
        who=next((r for r in rows if r["name"]==item.get("run")),ref)
        plan.append(("review",who,11*FPS,"关键赛段   /   "+item.get("title","实验复盘"),item))
    plan.append(("summary",ref,17*FPS,"",None))
    return plan

def generate(root,s,author,notes,only=None,rate=1):
    v=Viewer()
    fl=None
    try:
        for kind,row,count,title,item in script(s,notes,only):
            print(f'{kind:10s}  {row["name"]:6s} {count/FPS:7.2f} s',flush=True)
            if kind=="summary":
                frame=summary_panel(s,author).tobytes()
                for _ in range(count):yield frame
                continue
            if fl is None or row["name"]!=fl.name:
                fl=Flight(root,row)
            if kind in ("review","question"):
                gate=int(item.get("gate",1))
                t0,t1=fl.section(gate,float(item.get("pre",4)),float(item.get("post",1)))
                note=(item.get("label",""),item.get("body",""))
                title+="     ×"+f"{(t1-t0)*FPS/count:.2f}"
            else:
                t0,t1=0.,fl.tmax
                note=None
            motion=5*FPS if kind=="race" else count-FPS if kind=="full" else count
            increment=rate if kind in ("review","intro","question") else 1
            for pos in range(0,motion,increment):
                u=pos/max(1,motion-1)
                t=t0+u*(t1-t0)
                if kind=="full":t=min(pos/FPS,t1)
                if kind=="intro":
                    angle=83+16*u
                    render=v.render(fl,t,angle)
                    frame=cover(render,fl,s,author,notes.get("method","见课程报告。"))
                else:
                    side=gate if (kind=="review" or kind=="question") and item.get("side") and gate<=fl.n else None
                    render=v.render(fl,t,side=side)
                    frame=dashboard(render,fl,t,title,author,note)
                    if item and item.get("training"):
                        chart_image=training_panel(root.parent/"training"/"training.csv")
                        if chart_image is not None: frame.paste(chart_image,(35,311))
                    if fl.p2 and notes.get("speeds"):
                        ch=int(fl.choice[fl.index(t)])
                        if 0<=ch<len(notes["speeds"]):
                            overlay=ImageDraw.Draw(frame)
                            panel(overlay,(561,533,876,567),INK,4)
                            tx(overlay,(718,550),f"候选 {ch+1:02d}  ·  参考过门速度 {notes['speeds'][ch]:.2f} m/s",16,ORNG,False,False,"mm")
                b=frame.tobytes()
                for _ in range(min(increment,motion-pos)):yield b
            if motion<count:
                frame=dashboard(v.render(fl,fl.tmax),fl,fl.tmax,title,author,None,True).tobytes()
                for _ in range(count-motion):yield frame
    finally:
        v.close()

def encode(args):
    root=args.results
    s=load_result(root)
    notes=json.loads(args.notes.read_text("utf-8-sig")) if args.notes else {}
    args.output.parent.mkdir(exist_ok=True,parents=True)
    cmd=[imageio_ffmpeg.get_ffmpeg_exe(),"-nostdin","-hide_banner","-loglevel","error","-y",
         "-f","rawvideo","-pix_fmt","rgb24","-s",f"{W}x{H}","-r",str(FPS),"-i","pipe:0"]
    if args.audio:cmd+=["-i",str(args.audio),"-c:a","aac","-b:a","112k","-af","apad","-shortest"]
    cmd+=["-vcodec","libx264","-preset","veryfast","-threads","3","-crf","19","-pix_fmt","yuv420p",
          "-movflags","+faststart","-metadata",f'title={s["project"]}  {s["run_id"]}',str(args.output)]
    n=0
    with subprocess.Popen(cmd,stdin=subprocess.PIPE,creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0)) as proc:
        try:
            for frame in generate(root,s,args.author,notes,args.run,args.step):
                proc.stdin.write(frame)
                n+=1
        finally:
            proc.stdin.close()
        if proc.wait()!=0:raise RuntimeError("视频编码失败。")
    print(f"已录制 {n} 帧，时长 {n/FPS:.2f} 秒，批次 {s['run_id']}，文件 {args.output}")

def main():
    ap=argparse.ArgumentParser(description="根据裁判实测文件渲染赛后录像，不运行控制程序。")
    ap.add_argument("--results",type=Path,default=Path("results"),help="裁判输出目录，可切换为 practice")
    ap.add_argument("--output",type=Path,default=Path("replay.mp4"))
    ap.add_argument("--author",default="请填写姓名与学号")
    ap.add_argument("--notes",type=Path,help="自定义说明 JSON 文件")
    ap.add_argument("--audio",type=Path,help="可选的完整配音 WAV 文件，开头从视频零秒算起")
    ap.add_argument("--run",help="只回放一场，例如 T1 或 demo")
    ap.add_argument("--step",type=int,default=1,choices=[1,2],help="仅讲解部分可减少重绘次数")
    encode(ap.parse_args())

if __name__=="__main__":
    main()

