"""只使用练习配置。试验结果按方案名分目录，不覆盖正式比赛。"""
from run import ROOT,fly,np,json,sys
param=json.loads((ROOT/'config/parameters.yaml').read_text('utf8'))
nom=np.array(json.loads((ROOT/'config/map.json').read_text()),float)
tr=np.load(ROOT/'config/practice.npz')
seed=int(tr['seeds'][0])
if len(nom)==12:
    names=['A','B','C']
    gates=[tr['maps'][0]]*3
    changes=[{'noise':[.04,0,0]},{'noise':[.04,.10,0]},{'noise':[.09,.10,.60]}]
else:
    names=['left','right']
    gates=np.load(ROOT/'config/pair.npz')['maps']
    changes=[{},{}]
tag=sys.argv[1] if len(sys.argv)>1 else 'test'
if not tag.replace('_','').isalnum():sys.exit('试验名只允许文字、数字和下划线')
out=ROOT/'experiments'/tag
rows=[]
for name,gate,params in zip(names,gates,changes):
    result=fly(name,seed,gate,nom,{**param,**params},out)
    print(result,flush=True)
    rows.append(result)
(out/'trial.json').write_text(json.dumps(rows,indent=2))
