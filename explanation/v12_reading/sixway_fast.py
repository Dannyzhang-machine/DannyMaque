"""Greedy inference for the same explicit discard strategy as the human-data probe.
One graph per bucket; full-precision reader features and all legal discard IDs.
"""
import numpy as np
import torch
from common import BASE, SP_EV_ROW, SP_MAX_EV_ROW, SP_WIN_ROW, SP_REQ_START
from pay import hidden
class FastScore:
    def __init__(self,m,h):
        self.m,self.h=m,h
        self.base=torch.tensor(BASE,device='cuda',dtype=torch.long)
        self.seat=torch.arange(3,device='cuda')
        self.seatid=torch.eye(3,device='cuda')
        self.isfive=((self.base==4)|(self.base==13)|(self.base==22)).float()
        self.grid={}
        self.stream=torch.cuda.Stream()
        self.maxb=128
        self.host=torch.empty(self.maxb,1012,34,pin_memory=True)
        self.host_mask=torch.empty(self.maxb,46,dtype=torch.bool,pin_memory=True)
        self.cpu_out=torch.empty(self.maxb,dtype=torch.long,pin_memory=True)
        self.stream.wait_stream(torch.cuda.current_stream())

    def decide(self,o,mask):
        b=o.shape[0]
        x=hidden(self.m,o)
        p=self.m.ron_head(x).sigmoid().index_select(2,self.base)
        # A hand after the draw contains at most 14 distinct legal discards.
        # Use fixed-width gather to avoid nonzero's GPU->host synchronization.
        legal=mask[:,:37]
        ids=legal.float().topk(14,dim=1,sorted=False).indices
        base=self.base[ids]
        wind=o[:,26,27:31].argmax(1)
        dealer=((wind[:,None]+1+self.seat)%4==0)
        melds=(o[:,771:831].reshape(b,3,4,5,34)[:,:,:,:4]>.5).any((-1,-2)).sum(2)
        extra=torch.stack((dealer,o[:,857:860,0],o[:,719:722,0]*12, melds),-1)
        tiles=x.transpose(1,2).gather(1,base[:,:,None].expand(-1,-1,192))
        pc=p.gather(2,ids[:,None,:].expand(-1,3,-1))
        feats=torch.cat((tiles[:,None].expand(-1,3,-1,-1),
                         x.mean(2)[:,None,None].expand(-1,3,14,-1),
                         extra[:,:,None].expand(-1,-1,14,-1),
                         self.seatid[None,:,None].expand(b,-1,14,-1),
                         (ids>=34)[:,None,:,None].expand(-1,3,-1,-1),
                         pc[:,:,:,None],
                         self.isfive[ids][:,None,:,None].expand(-1,3,-1,-1)),dim=-1)
        pay=self.h(feats).squeeze(-1)*5200.
        loss=(pc*pay).sum(1)
        risk=torch.zeros_like(p[:,0]).scatter_(1,ids,loss)
        ev=(o[:,SP_EV_ROW]*o[:,SP_MAX_EV_ROW,0:1]*100000.).index_select(1,self.base)
        outs=o[:,SP_REQ_START:SP_REQ_START+34].sum(2).index_select(1,self.base)
        win=o[:,SP_WIN_ROW].index_select(1,self.base)
        a=torch.where(ev.amax(1,keepdim=True)>0,ev,outs*40.)
        scores=(a.double()-risk.double()).masked_fill(~legal,-torch.inf)
        ties=legal&(scores==scores.amax(1,keepdim=True))
        best=win.masked_fill(~ties,-torch.inf).argmax(1)
        ok=((1.-(1.-p).prod(1)<=.20)&legal).any(1)
        return torch.where(mask[:,37]&ok,37,best)
    @torch.inference_mode()
    def graph(self,b):
        if b not in self.grid:
            o=torch.zeros((b,1012,34),device='cuda')
            m=torch.zeros((b,46),device='cuda',dtype=torch.bool)
            m[:,:5]=True
            for _ in range(3):self.decide(o,m)
            g=torch.cuda.CUDAGraph()
            with torch.cuda.graph(g,stream=self.stream,capture_error_mode='thread_local'):
                a=self.decide(o,m)
            self.grid[b]=g,o,m,a
        return self.grid[b]
    @torch.inference_mode()
    def __call__(self,o,m):
        assert m[:,:37].sum(1).max()<=14
        parts=[]
        with torch.cuda.stream(self.stream):
            for j in range(0,len(o),self.maxb):
                n=min(self.maxb,len(o)-j)
                size=next(b for b in (8,32,64,128) if n<=b)
                g,x,q,y=self.graph(size)
                self.host.numpy()[:n]=o[j:j+n]
                self.host_mask.numpy()[:n]=m[j:j+n]
                x[:n].copy_(self.host[:n],non_blocking=True)
                q[:n].copy_(self.host_mask[:n],non_blocking=True)
                g.replay()
                self.cpu_out[:n].copy_(y[:n],non_blocking=True)
                self.stream.synchronize()
                parts.append(self.cpu_out[:n].numpy().copy())
        return parts[0] if len(parts)==1 else np.concatenate(parts)
