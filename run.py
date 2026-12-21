"""统一比赛入口。默认使用课程练习配置，正式批次交赛前分发的 official.npz。"""
import os
os.environ["OPENBLAS_NUM_THREADS"]="1"
import argparse, csv,json,hashlib,sys
from pathlib import Path
import numpy as np
import mujoco as mj
from arena import DT,TS,START,ROOT,attitude,Judge,view,model_xml

def initialise(gates,seed):
    m=mj.MjModel.from_xml_string(model_xml(gates))
    d=mj.MjData(m)
    rng=np.random.default_rng(seed)
    d.qpos[:3]=START+rng.uniform(-.12,.12,3)
    d.qvel[:3]=rng.uniform(-.12,.12,3)
    mj.mj_forward(m,d)
    phase=rng.uniform(0,2*np.pi,3)
    return m,d,rng,phase

def advance(m,d,cmd,phase,judge,j,wind=.25,pass_xyz=None):
    rot=d.xmat[1].reshape(3,3)
    d.xfrc_applied[1,:3]=rot[:,2]*cmd[0]+wind*np.sin(phase+np.array([1.2,.7,.5])*d.time)
    d.xfrc_applied[1,3:]=rot@cmd[1:]
    prev=d.qpos[:3].copy()
    mj.mj_step(m,d)
    ev=judge.step(prev,d.qpos[:3],j,d.time-DT,d.ncon)
    if pass_xyz is not None and ev and ev[0]=='pass':
        # 与裁判一致，使用未舍入的穿越时刻对该 4 ms 物理步两端的球心坐标插值。
        a=(ev[1]-(d.time-DT))/DT
        pass_xyz.append(prev+a*(d.qpos[:3]-prev))
    return ev

def sense(d,renderer,direction,rng):
    cam=view(direction)
    d.cam_xmat[0]=cam.ravel()
    d.cam_xpos[0]=d.qpos[:3]-.22*cam[:,2]
    renderer.update_scene(d,camera='fpv')
    z=renderer.render()
    z=np.clip(z+rng.normal(0,.02,z.shape),0.,20.).astype('f')
    return z,cam

def fly(name,seed,gates,nominal,params,dest=None,hook=None,debug=False):
    from src.pilot import Pilot
    m,d,rng,phase=initialise(gates,seed)
    imu=np.random.default_rng(seed+50)
    images=np.random.default_rng(seed+113)
    j=0
    p2=len(gates)==16
    judge=Judge(gates)
    pilot=Pilot((nominal if p2 else gates).copy(),dict(params))
    last_fix=START.copy()
    empty=np.full(3,np.nan)
    lastv=d.qvel[:3].copy()
    sigma,loss,wind=params.get('noise',[.04,.10,.25])
    data={k:[] for k in 'time qpos velocity target estimate normal choice ref plan depth depth_t cam cam_pos xhat y acc control lock'.split()}
    errors=[]
    lastj=-1
    renderer=None
    if p2:
        renderer=mj.Renderer(m,height=96,width=160)
        renderer.enable_depth_rendering()
    try:
        passed=[]
        pass_xyz=[]
        status='timeout'
        finish=90.
        for k in range(22500):
            if k%5==0:
                t=float(d.time)
                a=(d.qvel[:3]-lastv)/TS+imu.normal(0,.18,3) if k else None
                lastv=d.qvel[:3].copy()
                y=d.qpos[:3]+rng.normal(size=3)*sigma if k%10==0 and (not k or rng.random()>=loss) else None
                if y is not None:last_fix=y.copy()
                frame=None
                if p2 and (k%25==0 or j!=lastj):
                    direction=pilot.aim(j) if callable(getattr(pilot,'aim',None)) else nominal[j,:3]-last_fix
                    frame=sense(d,renderer,direction,images)
                requested=np.asarray(pilot.step(t,j,y,a,frame),dtype=float).copy()
                if requested.shape!=(3,) or not np.isfinite(requested).all():
                    raise ValueError('Pilot.step 须返回三个有限数，形状 (3,)')
                u=requested
                cmd=attitude(d,u)
                if hook and j!=lastj:hook(m,d,phase,judge,pilot,frame)
                if j!=lastj and debug:
                    print('G',j+1,'t',round(t,2),'u',requested,flush=True)
                lastj=j
                if j in getattr(pilot,'locks',{}):
                    ph,nh=np.asarray(pilot.locks[j],float)
                    err=np.linalg.norm(ph-gates[j,:3])
                    ang=np.degrees(np.arccos(np.clip(nh@judge.n[j],-1,1)))
                    if errors and errors[-1][0]==j: errors.pop()
                    errors.append((j,err,ang))
                if dest:
                    if frame:
                        for key,value in zip(('depth','depth_t','cam','cam_pos'),(frame[0],t,frame[1],d.qpos[:3]-.22*frame[1][:,2])):
                            data[key].append(value)
                    if k%25==0 or len(data['target'])==0 or data['target'][-1]!=j:
                        preview=np.asarray(pilot.preview(t),float).copy() if callable(getattr(pilot,'preview',None)) else np.full((12,3),np.nan)
                    center=np.asarray(getattr(pilot,'c',empty),float).copy()
                    normal=np.asarray(getattr(pilot,'n',empty),float).copy()
                    ref=np.asarray(getattr(pilot,'ref',empty),float).copy()
                    xhat=np.asarray(getattr(pilot,'x',np.full((2,3),np.nan)),float).copy()
                    for key,value in zip(('time','qpos','velocity','target','estimate','normal','choice','ref','plan','xhat','y','acc','control','lock'),
                        (t,d.qpos.copy(),d.qvel[:3].copy(),j,center,normal,int(getattr(pilot,'choice',-1)),ref,preview,xhat,
                        np.full(3,np.nan) if y is None else y,np.zeros(3) if a is None else a,u,bool(getattr(pilot,'detected',False)))):
                        data[key].append(value)
            ev=advance(m,d,cmd,phase,judge,j,wind,pass_xyz)
            if ev:
                status,finish,idx=ev
                if status=='pass':
                    j+=1
                    passed.append(round(finish,6))
                    if j==len(gates):
                        status='finish'
                        break
                else:break
    finally:
        if renderer is not None:renderer.close()
    if debug: print('last',d.qpos[:3],gates[min(j,len(gates)-1),:3],errors,flush=True)
    row=dict(name=name,status=status,passed=j,time_s=round(finish,6),id='',locks=len(errors),targets=min(j+1,len(gates)),
        center_mae=round(float(np.mean([e[1] for e in errors])),5) if errors else None,
        angle_deg=round(float(np.mean([e[2] for e in errors])),4) if errors else None,net_calls=int(getattr(pilot,'decisions',0)))
    if dest:
        dest.mkdir(parents=True,exist_ok=True)
        np.savez_compressed(dest/(name+'.npz'),gates=gates,nominal=nominal,passes=passed,pass_xyz=np.asarray(pass_xyz).reshape(-1,3),pose_errors=np.asarray(errors),final_qpos=d.qpos,**data)
    return row


def statistics(project,rows):
    """按原始日志统计完赛情况和有效用时。"""
    if project!='P1':raise ValueError('作业编号错误')
    finishes={r['name']:r['time_s'] for r in rows if r['status']=='finish'}
    times=sorted(finishes[n] for n in ('T1','T2','T3') if n in finishes)
    wins=[f'R{j:02}' in finishes for j in range(1,11)]
    result=dict(best_s=times[0] if times else None,second_s=times[1] if len(times)>1 else None,
                standard_successes=len(times),successes=sum(wins))
    return result

def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def sources(src):
    files = [ROOT/'arena.py',ROOT/'run.py',src,ROOT/'config'/'parameters.yaml',ROOT/'config'/'map.json']
    files += sorted((ROOT/'src').rglob('*.py')) + sorted((ROOT/'weights').glob('*.*'))
    return {p.relative_to(ROOT).as_posix(): digest(p) for p in files if p.is_file()}

def batch_id(project, fingerprint, rows):
    plain = [dict(r, id='') for r in rows]
    key = hashlib.sha256(json.dumps([fingerprint,plain],sort_keys=True).encode()).hexdigest()[:12].upper()
    return project + '-' + key

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('batch',choices=['practice','official'],nargs='?',default='practice')
    ap.add_argument('--debug',action='store_true')
    args=ap.parse_args()
    config=ROOT/'config'
    param=json.loads((config/'parameters.yaml').read_text('utf8'))
    project=param['project']
    if project!='P1':sys.exit('作业编号与工程不符')
    if args.batch=='official' and 'noise' in param:sys.exit('比赛不得更改噪声')
    nom=np.array(json.loads((config/'map.json').read_text()),float)
    src=config/(args.batch+'.npz')
    if not src.exists():sys.exit('请将课程发布的正式比赛配置存为 config/official.npz')
    cases=np.load(src)
    out=ROOT/('results' if args.batch=='official' else 'practice')
    out.mkdir(exist_ok=True)
    if args.batch=='official':
        required=['T1','T2','T3']+[f'R{i:02}' for i in range(1,11)]
        if (cases['names'].tolist()!=required or cases['maps'].shape!=(13,12,5)
                or cases['seeds'].shape!=(13,)):
            sys.exit('请使用作业一的正式配置，含 13 场十二环赛道。')
    fingerprint=sources(src)
    rows=[]
    for name,seed,gates in zip(cases['names'],cases['seeds'],cases['maps']):
        row=fly(str(name),int(seed),gates,nom,param,out/'trajectories',debug=args.debug)
        rows.append(row)
        print(row,flush=True)
    rid=batch_id(project,fingerprint,rows)
    for r in rows:r['id']=rid+'-'+r['name']
    summary=dict(project=project,batch=args.batch,run_id=rid,runs=rows,**statistics(project,rows),files=fingerprint)
    (out/'summary.json').write_text(json.dumps(summary,indent=2),'utf8')
    with (out/'runs.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    if args.batch=='official':
        print(rid,statistics(project,rows))
    else:
        print(rid,'练习记录已保存。')
if __name__=='__main__':main()
