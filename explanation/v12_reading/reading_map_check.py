"""Unsmoothed comparisons for the A1 phase diagram; bootstrap whole matches."""
from reading_map_raw import out,load,sha,np,json,D,Path
from value_inputs import read
def compute():
    t=dict(np.load(out/'all.npz'))
    x=t['closest_x'];y=t['closest_y']
    d=read();g=d.g
    assert np.allclose(np.abs(x-y),d.gap[:,1])
    assert (d.g==t['g']).all()
    n=len(g);sel=d.sel;B=2500
    rng=np.random.default_rng(20261229)
    w=np.zeros((B+1,1030));w[0]=1
    for b in [0,1]:
        ix=np.unique(g[sel==b])
        w[1:,ix]=rng.multinomial(len(ix),np.full(len(ix),1/len(ix)),size=B)
    def boot(z):return w@np.bincount(g,weights=z,minlength=1030)
    def ci(z):return [z[0].item(),*np.quantile(z[1:],[.025,.975]).tolist()]
    yes=np.ones(n,bool)
    band=(x>0)&(y>=.5*x)&(y<=2*x)
    regs={'all':yes,'band':band,'above':(y>2*x),'below':(y<.5*x),'tie':(x==0)&(y==0),
          'small':band&(x<50),'large':band&(x>=50),'two':(d.move==1),'other':(d.move>1)}
    assert np.all(np.sum([regs[k] for k in ('band','above','below','tie')],0)==1)
    for width in (1.5,3):regs[str(width)]=(x>0)&(y>=x/width)&(y<=x*width)
    for name,mask in [('sample',sel),('other',~sel)]:regs['band'+name]=band&mask
    for mode in ['fixed','matched','safe']:
        r0=np.zeros(len(x));r1=-t[mode+'_loss1']-t[mode+'_cost1'];r2=-t[mode+'_loss2']-t[mode+'_cost2']
        total=boot(r2)
        summary={}
        for name,m in regs.items():
            if not m.any():continue
            den=boot(m);info=dict(n=int(m.sum()),games=len(np.unique(g[m])),rate=m.mean().item(),
                gain_share=ci(boot(m*r2)/total),change_share=ci(boot(m*t[mode+'_change2'])/boot(t[mode+'_change2'])))
            for key,z in dict(bag=r1,seq=r2-r1,total=r2,flip=t[mode+'_change2'],flip_bag=t[mode+'_change1'],
                     saved=-t[mode+'_loss2'],cost=t[mode+'_cost2'],extra=(d.move>1),third_gain=r2*(d.move>1)).items():
                info[key]=ci(boot(z*m)/den)
            summary[name]=info
            if mode=='fixed' or name=='band':
                print(mode,name,info['n'],np.round([info[k][0] for k in ('bag','seq','total','flip','change_share','gain_share','third_gain')],3),np.round(info['total'][1:],2))
        if mode=='fixed':
            diff={}
            for k,z in [('gain',r2),('change',t['fixed_change2'])]:
                diff[k]=ci(boot(z*regs['large'])/boot(regs['large'])-boot(z*regs['small'])/boot(regs['small']))
            summary['differences']=diff
        (out/(mode+'.json')).write_text(json.dumps(summary,indent=1,allow_nan=False))
if __name__=='__main__':compute()
