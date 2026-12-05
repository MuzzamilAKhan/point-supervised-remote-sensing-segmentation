"""Point-supervised aerial road segmentation, PyTorch."""
import argparse, csv, json, random, re, subprocess
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

IGNORE=255
CONFIGS=[('uniform_32',32,'uniform'),('uniform_256',256,'uniform'),('balanced_32',32,'balanced'),('balanced_256',256,'balanced'),('dense_ce',0,'dense')]

def partial_cross_entropy(logits,target):
    """Mean cross entropy over annotated pixels only; safe for empty masks."""
    valid=target!=IGNORE
    if not valid.any():
        return logits.sum()*0.0
    return F.cross_entropy(logits,target,ignore_index=IGNORE,reduction='sum')/valid.sum()

def sample_points(mask,budget,strategy,rng):
    flat=mask.reshape(-1); valid=np.flatnonzero(flat!=IGNORE); k=min(budget,len(valid))
    if strategy=='uniform':
        chosen=rng.choice(valid,k,replace=False)
    elif strategy=='balanced':
        picks=[]
        for cls in (0,1):
            pool=np.flatnonzero(flat==cls); n=min(len(pool),k//2+(k%2 if cls==1 else 0))
            picks.extend(rng.choice(pool,n,replace=False).tolist())
        remaining=np.setdiff1d(valid,picks)
        picks.extend(rng.choice(remaining,k-len(picks),replace=False).tolist())
        chosen=np.asarray(picks,dtype=int)
    else: raise ValueError(strategy)
    sparse=np.full(flat.shape,IGNORE,dtype=np.int64); sparse[chosen]=flat[chosen]
    return sparse.reshape(mask.shape)

def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark=False; torch.backends.cudnn.deterministic=True

def load_real(root,size):
    root=Path(root); extensions={'.png','.jpg','.jpeg','.tif','.tiff'}
    images={p.stem:p for p in (root/'images').iterdir() if p.suffix.lower() in extensions}
    masks={p.stem:p for p in (root/'masks').iterdir() if p.suffix.lower() in extensions}
    if not images or images.keys()!=masks.keys(): raise ValueError('Expected matching image/mask stems.')
    samples=[]
    for name in sorted(images):
        with Image.open(images[name]) as im: x=np.array(im.convert('RGB').resize((size,size),Image.Resampling.BILINEAR))
        with Image.open(masks[name]) as im: raw=np.array(im.convert('L').resize((size,size),Image.Resampling.NEAREST))
        y=(raw>(0 if raw.max()<=1 else 127)).astype(np.int64)
        group=re.sub(r'_\d+$','',name) # presumed source tile, confirm for other datasets
        samples.append((name,group,x,y))
    return samples

def synthetic_samples(n,size):
    """Procedural road-like fixtures, NOT actual remote sensing imagery."""
    samples=[]
    for i in range(n):
        rng=np.random.default_rng(6000+i); m=Image.new('L',(size,size)); d=ImageDraw.Draw(m)
        for _ in range(int(rng.integers(1,4))):
            coords=[(0,int(rng.integers(size))),(size//2,int(rng.integers(size))),(size-1,int(rng.integers(size)))]
            if rng.random()<.5: coords=[(b,a) for a,b in coords]
            d.line(coords,fill=1,width=int(rng.integers(3,7)),joint='curve')
        y=np.array(m,dtype=np.int64)
        base=rng.normal([65,112,60],[20,24,18],(size,size,3))
        for _ in range(8):
            a,b=rng.integers(0,size-8,2); base[a:a+8,b:b+8]+=rng.uniform(-35,60)
        road=rng.normal([145,145,141],[20,20,20],(size,size,3))
        x=np.clip(np.where(y[...,None]==1,road,base),0,255).astype(np.uint8)
        samples.append((f'synthetic_{i:03}',f'scene_{i:03}',x,y))
    return samples

def split_groups(samples):
    groups=sorted({s[1] for s in samples}); np.random.default_rng(2026).shuffle(groups)
    if len(groups)<5: raise ValueError('Need at least five source groups.')
    a=int(.7*len(groups)); b=min(max(a+1,int(.85*len(groups))),len(groups)-1)
    return [[s for s in samples if s[1] in set(g)] for g in (groups[:a],groups[a:b],groups[b:])]

class RoadDataset(Dataset):
    def __init__(self,samples,budget=0,strategy='dense',seed=0):
        self.images=[s[2] for s in samples]
        self.targets=[s[3] if strategy=='dense' else sample_points(s[3],budget,strategy,np.random.default_rng(np.random.SeedSequence([seed,i]))) for i,s in enumerate(samples)]
    def __len__(self): return len(self.images)
    def __getitem__(self,i):
        return torch.from_numpy(self.images[i].copy()).permute(2,0,1).float()/255,torch.from_numpy(self.targets[i].copy()).long()

def block(a,b):
    return nn.Sequential(nn.Conv2d(a,b,3,padding=1,bias=False),nn.GroupNorm(4,b),nn.ReLU(),nn.Conv2d(b,b,3,padding=1,bias=False),nn.GroupNorm(4,b),nn.ReLU())

class UNet(nn.Module):
    def __init__(self):
        super().__init__(); self.e1=block(3,8); self.e2=block(8,16); self.mid=block(16,32)
        self.u2=nn.ConvTranspose2d(32,16,2,2); self.d2=block(32,16)
        self.u1=nn.ConvTranspose2d(16,8,2,2); self.d1=block(16,8); self.head=nn.Conv2d(8,2,1)
    def forward(self,x):
        a=self.e1(x); b=self.e2(F.max_pool2d(a,2)); c=self.mid(F.max_pool2d(b,2))
        d=self.d2(torch.cat([self.u2(c),b],1)); e=self.d1(torch.cat([self.u1(d),a],1)); return self.head(e)

@torch.no_grad()
def evaluate(model,loader,device):
    model.eval(); cm=torch.zeros((2,2),dtype=torch.long)
    for x,y in loader:
        pred=model(x.to(device)).argmax(1).cpu(); valid=y!=IGNORE
        cm+=torch.bincount(2*y[valid]+pred[valid],minlength=4).reshape(2,2)
    c=cm.numpy().astype(float); tp=np.diag(c); union=c.sum(0)+c.sum(1)-tp
    iou=np.divide(tp,union,out=np.full(2,np.nan),where=union>0)
    denom=c.sum(0)+c.sum(1); dice=2*tp[1]/denom[1] if denom[1] else float('nan')
    return {'miou':float(np.nanmean(iou)),'road_iou':float(iou[1]),'road_f1':float(dice),'accuracy':float(tp.sum()/c.sum()),'confusion':cm.tolist()}

def train_one(train,val,test,config,seed,args,out,device):
    name,budget,strategy=config; seed_all(seed); ds=RoadDataset(train,budget,strategy,seed)
    loader=DataLoader(ds,batch_size=args.batch_size,shuffle=True,generator=torch.Generator().manual_seed(seed))
    vl=DataLoader(RoadDataset(val),batch_size=args.batch_size); tl=DataLoader(RoadDataset(test),batch_size=args.batch_size)
    model=UNet().to(device); opt=torch.optim.AdamW(model.parameters(),lr=args.lr); best=-1; history=[]
    for epoch in range(1,args.epochs+1):
        model.train(); total=0.; points=0
        for x,y in loader:
            x=x.to(device); y=y.to(device); opt.zero_grad(set_to_none=True)
            loss=partial_cross_entropy(model(x),y); loss.backward(); opt.step()
            count=int((y!=IGNORE).sum()); total+=loss.item()*count; points+=count
        vm=evaluate(model,vl,device); history.append({'epoch':epoch,'train_loss':total/max(points,1),'val_miou':vm['miou']})
        if vm['miou']>best:
            best=vm['miou']; best_epoch=epoch; best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
    model.load_state_dict(best_state); metrics=evaluate(model,tl,device); run=out/f'{name}_seed{seed}'; run.mkdir(exist_ok=True)
    torch.save(best_state,run/'model.pt'); (run/'history.json').write_text(json.dumps(history,indent=2))
    target=np.stack(ds.targets); count=int((target!=IGNORE).sum()); road=int((target==1).sum())
    with torch.no_grad():
        xx,_=RoadDataset(test)[0]; pred=model(xx[None].to(device)).argmax(1)[0].cpu().numpy()
    np.save(run/'prediction.npy',pred)
    row={'config':name,'seed':seed,'budget':budget if budget else args.size**2,'strategy':strategy,'labeled_fraction':count/target.size,'road_fraction_labeled':road/count,'best_epoch':best_epoch,'val_miou':best,**metrics}
    print(json.dumps(row),flush=True); return row

def tests():
    torch.manual_seed(1); z=torch.randn(1,2,2,2,requires_grad=True); y=torch.tensor([[[0,IGNORE],[1,IGNORE]]])
    loss=partial_cross_entropy(z,y); expected=F.cross_entropy(z.permute(0,2,3,1)[y!=IGNORE],y[y!=IGNORE]); torch.testing.assert_close(loss,expected)
    loss.backward(); assert torch.count_nonzero(z.grad.permute(0,2,3,1)[y==IGNORE])==0
    z2=z.detach().clone().requires_grad_(); zero=partial_cross_entropy(z2,torch.full_like(y,IGNORE)); zero.backward(); assert zero.item()==0 and torch.count_nonzero(z2.grad)==0
    dense=torch.zeros_like(y); torch.testing.assert_close(partial_cross_entropy(z,dense),F.cross_entropy(z,dense))
    mask=np.zeros((16,16),dtype=np.int64); mask[:2]=1
    for strategy in ('uniform','balanced'):
        p=sample_points(mask,32,strategy,np.random.default_rng(4)); q=sample_points(mask,32,strategy,np.random.default_rng(4)); assert np.array_equal(p,q) and (p!=IGNORE).sum()==32 and np.array_equal(p[p!=IGNORE],mask[p!=IGNORE])
        if strategy=='balanced': assert (p==1).sum()==16
    p=sample_points(np.zeros((4,4),dtype=np.int64),10,'balanced',np.random.default_rng(0)); assert (p==0).sum()==10
    assert UNet()(torch.zeros(2,3,32,32)).shape==(2,2,32,32)
    print('Loss, gradient, sampler and network tests passed.',flush=True)

def summarize(rows,out,train,test,args):
    keys=['miou','road_iou','road_f1','accuracy','labeled_fraction','road_fraction_labeled']; summary=[]
    for name,_,_ in CONFIGS:
        ss=[r for r in rows if r['config']==name]
        summary.append({'config':name,**{k:float(np.mean([r[k] for r in ss])) for k in keys},**{k+'_sd':float(np.std([r[k] for r in ss],ddof=1)) if len(ss)>1 else 0.0 for k in keys}})
    for filename,items in [('runs.csv',rows),('summary.csv',summary)]:
        with (out/filename).open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(items[0])); w.writeheader(); w.writerows(items)
    (out/'results.json').write_text(json.dumps({'dataset':args.dataset,'settings':vars(args),'runs':rows,'summary':summary},indent=2))
    labels=[s['config'] for s in summary]; xs=np.arange(len(labels)); fig,ax=plt.subplots(figsize=(8,3.5))
    ax.bar(xs-.18,[s['miou'] for s in summary],.36,yerr=[s['miou_sd'] for s in summary],label='mIoU',capsize=3); ax.bar(xs+.18,[s['road_iou'] for s in summary],.36,yerr=[s['road_iou_sd'] for s in summary],label='Road IoU',capsize=3)
    ax.set_xticks(xs,labels,rotation=15); ax.set_ylim(0,1.05); ax.set_ylabel('Score'); ax.legend(); ax.set_title(f'{args.dataset.upper()} | test, mean ± sample SD'); fig.tight_layout(); fig.savefig(out/'metrics.png',dpi=160); plt.close(fig)
    _,_,x,y=train[0]; fig,ax=plt.subplots(1,4,figsize=(10,2.8)); ax[0].imshow(x); ax[0].set_title('Training image'); ax[1].imshow(y,cmap='gray',vmin=0,vmax=1); ax[1].set_title('Dense reference')
    for j,strategy in enumerate(('uniform','balanced'),2):
        p=sample_points(y,32,strategy,np.random.default_rng(np.random.SeedSequence([args.seeds[0],0]))); ax[j].imshow(x); r,c=np.where(p!=IGNORE); ax[j].scatter(c,r,c=p[r,c],cmap='coolwarm',vmin=0,vmax=1,s=7); ax[j].set_title(strategy+' / 32')
    for a in ax:a.axis('off')
    fig.tight_layout(); fig.savefig(out/'points.png',dpi=160); plt.close(fig)
    _,_,x,y=test[0]; fig,ax=plt.subplots(1,7,figsize=(14,2.6)); ax[0].imshow(x); ax[0].set_title('Test RGB'); ax[1].imshow(y,cmap='gray',vmin=0,vmax=1); ax[1].set_title('Truth')
    for a,(name,_,_) in zip(ax[2:],CONFIGS): a.imshow(np.load(out/f'{name}_seed{args.seeds[0]}'/'prediction.npy'),cmap='gray',vmin=0,vmax=1); a.set_title(name,fontsize=9)
    for a in ax:a.axis('off')
    fig.tight_layout(); fig.savefig(out/'predictions.png',dpi=160); plt.close(fig)

def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--dataset',choices=['real','synthetic'],default='real'); p.add_argument('--data-dir',default='data/Road_seg_dataset'); p.add_argument('--download',action='store_true'); p.add_argument('--output',default='results_real'); p.add_argument('--size',type=int,default=128); p.add_argument('--epochs',type=int,default=20); p.add_argument('--batch-size',type=int,default=8); p.add_argument('--lr',type=float,default=.002); p.add_argument('--seeds',type=int,nargs='+',default=[11,22,33]); p.add_argument('--synthetic-count',type=int,default=64); p.add_argument('--threads',type=int,default=2); p.add_argument('--test-only',action='store_true'); args=p.parse_args()
    torch.set_num_threads(args.threads); tests()
    if args.test_only:return
    if args.size<16 or args.size%4 or args.epochs<1 or args.batch_size<1: p.error('Invalid size, epochs or batch size')
    out=Path(args.output); out.mkdir(parents=True,exist_ok=True)
    if args.dataset=='real':
        root=Path(args.data_dir)
        if args.download and not root.exists():
            root.parent.mkdir(parents=True,exist_ok=True); subprocess.run(['git','clone','--depth','1','https://github.com/parth1620/Road_seg_dataset.git',str(root)],check=True)
        samples=load_real(root,args.size)
    else: samples=synthetic_samples(args.synthetic_count,args.size)
    train,val,test=split_groups(samples); print('Split:',len(train),len(val),len(test),flush=True)
    (out/'split.json').write_text(json.dumps({k:[{'id':s[0],'group':s[1]} for s in v] for k,v in [('train',train),('val',val),('test',test)]},indent=2))
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu'); print('Device:',device,'Torch:',torch.__version__,flush=True)
    rows=[train_one(train,val,test,c,s,args,out,device) for c in CONFIGS for s in args.seeds]; summarize(rows,out,train,test,args)
    print('Saved results to',out,flush=True)

if __name__=='__main__': main()
