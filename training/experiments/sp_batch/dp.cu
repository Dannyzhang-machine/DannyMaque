// Each warp evaluates one node. Lanes 0..16 are remaining turn offsets.
// Use the same left-to-right FP32 sums as Rust; no contraction or fast math.
#include <cuda_runtime.h>
#include <cstdint>
using U = uint32_t;
__global__ void expand_rows(const U* data,float* obs,int batch){
    int i=blockIdx.x;
    const U* header=data+data[9+batch+i];
    const float* values=reinterpret_cast<const float*>(header+1);
    float* dst=obs+i*1012*34;
    for(int j=threadIdx.x;j<1012*34;j+=blockDim.x)dst[j]=values[j/34];
    __syncthreads();
    for(int j=1012+2*threadIdx.x;j<int(*header);j+=2*blockDim.x)
        dst[int(values[j])]=values[j+1];
}
extern "C" int expand_batch(const U* data,float* obs,int batch,cudaStream_t stream){
    expand_rows<<<batch,512,0,stream>>>(data,obs,batch);
    return cudaGetLastError();
}
constexpr int H=17;
struct Values {float ten[H], win[H], ev[H];};
constexpr int WARPS=4;
#include "ura.cuh"
__device__ inline float points(bool dealer,int fu,int han){
    int base=han>=13?8000:han>=11?6000:han>=8?4000:han>=6?3000:han>=5?2000:min(2000,fu<<(2+han));
    int ko=((base+99)/100)*100,oya=((2*base+99)/100)*100;
    return float(dealer ? 3*oya : 2*ko+oya);
}

// Four lanes calculate all possible special-han combinations once per
// winning tile, then broadcast to the 17 turn lanes at the terminal layer.
__device__ inline float terminal(U f,U indicators,int left,int bonus){
    bool dealer=(f>>16)&1;
    if(f>>31)return float((dealer?48000:32000)*(f&255));
    int fu=f&255,han=((f>>8)&255)+bonus,k=(f>>17)&7;
    if(!k)return points(dealer,fu,han);
    float sum=0.f;
    if(k==1){
        int n0=left;
        for(int i=0;i<4;i++)n0-=(indicators>>(8*i))&255;
        for(int j=0;j<=4;j++){
            int nc=j?int((indicators>>(8*(j-1)))&255):n0;
            if(nc)sum+=points(dealer,fu,han+j)*(float(nc)/float(left));
        }
    }else{
        for(int j=0;j<13;j++){
            float p=ura[k-1][j];
            if(p!=0.f)sum+=points(dealer,fu,han+j)*p;
        }
    }
    return sum;
}

template<int level> __global__ void solve(const U* data,int pos,int end, Values* all) {
    const int id=pos+3*(blockIdx.x*WARPS+threadIdx.x/32);
    if(id>=end)return;
    const U* g=data+data[id];
    const U f=g[0];
    const int horizon=(f>>8)&255;
    int i=threadIdx.x%32;
    const U* e=data+data[id+2];
    const U header=*e++;
    int N=header&255;
    Values* base=all+g[2];
    Values &out=all[data[id+1]];
    float ten=0,win=0,ev=0;
    if constexpr(level%2==1){
        if(i>=horizon)return;
        int best=-1, priority=-1;
        for(int k=0;k<N;k++,e+=2){
            const Values &v=base[e[0]];
            int score=int(v.ev[i]),p=e[1];
            if(score>best || (score==best && p>priority)){
                best=score;priority=p;
                ten=v.ten[i];win=v.win[i];ev=v.ev[i];
            }
        }
    } else {
        // "n" is fixed at the beginning of the look-ahead, not per child.
        const int left=f&255, bad=left-int(header>>8);
        const bool riichi=(f>>21)&1;
        const bool dbl=(f>>22)&1;
        const bool last=(f>>23)&1;
        float miss=1;
        for(int j=0;j<i && j<horizon;j++)
            miss= j>=bad ? 0.f : miss*float(bad-j)/float(left-j);
        // All lanes take the same shuffles, including inactive offsets.
        for(int k=0;k<N;k++,e+=(level==0?3:2)){
            float scores[4];
            if constexpr(level==0){
                float v=i<4?terminal(e[1],e[2],left-int((f>>16)&15)-1,i):0.f;
                #pragma unroll
                for(int t=0;t<4;t++)scores[t]=__shfl_sync(0xffffffff,v,t);
            }
            const float p0=float(e[0])/float(max(1,left-i));
            for(int j=0;j<horizon;j++){
                float n=__shfl_sync(0xffffffff,miss,j);
                float p=__shfl_sync(0xffffffff,p0,j);
                if(i>j || n==0.f || miss==0.f)continue;
                float w=p*n/miss;
                if constexpr(level==0){
                    int plus=int(riichi && dbl && i==0)+int(riichi && j==i)+int(last && j==horizon-1);
                    win+=w;ev+=w*(plus==0?scores[0]:plus==1?scores[1]:plus==2?scores[2]:scores[3]);
                }else{
                    if constexpr(level==2)ten+=w;
                    if(j+1<horizon){
                        const Values &v=base[e[1]];
                        if constexpr(level>2)ten+=w*v.ten[j+1];
                        win+=w*v.win[j+1];ev+=w*v.ev[j+1];
                    }
                }
            }
        }
        if(i>=horizon)return;
    }
    out.ten[i]=ten;out.win[i]=win;out.ev[i]=ev;
}

__device__ inline float cap(float x){return fminf(fmaxf(x,0.f),1.f);}
__global__ void finish_low(const U* data,const Values* all,float* obs){
    int sample=blockIdx.x;
    U address=data[9+sample];if(!address)return;
    const U* g=data+address;
    const Values* base=all+g[2];
    const U f=g[0];
    const bool discard=(f>>20)&1, ready=((f>>16)&15)==0;
    const int horizon=(f>>8)&255;
    int n=g[1],lane=threadIdx.x%32,w=threadIdx.x/32;
    float* dst=obs+sample*1012*34;
    __shared__ float scale;
    __shared__ int show;
    if(threadIdx.x==0){
        float maxev=-1.f,bestwin=-1.f,bestten=-1.f;
        int required=-1,choice=-1,tie=-1;
        for(int j=0;j<n;j++){
            const U* r=g+3+j*4;
            const Values &v=base[r[0]];
            int rank=r[1]&0xfffff;
            if(rank>required){required=rank;choice=r[1]>>20;}
            float ev=fmaxf(v.ev[0],0.f),win=cap(v.win[0]),ten=ready?1.f:cap(v.ten[0]);
            if(ev>maxev || (ev==maxev && (win>bestwin || (win==bestwin &&
                (ten>bestten || (ten==bestten && rank>tie)))))){
                maxev=ev;bestwin=win;bestten=ten;tie=rank;
            }
        }
        if(discard)dst[959*34+choice]=1.f;
        scale=maxev<1.f?0.f:1.f/maxev;
        show=bestten>0.f;
        for(int j=0;j<34;j++){
            dst[889*34+j]=fminf(100000.f,maxev)/100000.f;
            dst[890*34+j]=fminf(30000.f,maxev)/30000.f;
        }
    }
    __syncthreads();
    for(int j=w;j<n;j+=blockDim.x/32){
        const U* r=g+3+j*4;
        int tile=r[1]>>20;
        const Values &v=base[r[0]];
        for(int t=lane;t<34;t+=32){
            if((r[2+t/32]>>(t%32))&1)dst[(discard?891+tile:960)*34+t]=1.f;
        }
        if(!show || lane>=horizon)continue;
        bool ok=true;
        for(int k=0;k<=lane;k++)if(!ready && v.ten[k]<=0.f)ok=false;
        if(!ok)continue;
        for(int t=discard?tile:0;t<(discard?tile+1:34);t++){
            dst[(961+lane)*34+t]=ready?1.f:cap(v.ten[lane]);
            dst[(978+lane)*34+t]=cap(v.win[lane]);
            dst[(995+lane)*34+t]=cap(fmaxf(v.ev[lane],0.f)*scale);
        }
    }
}
extern "C" int sp_dp(const U* h,const U* d,Values* tmp,float* obs,int batch,cudaStream_t stream){
    if(!h[8])return 0;
    #define RUN(L) if(h[L+1]>h[L])solve<L><<<(h[L+1]-h[L]+3*WARPS-1)/(3*WARPS),32*WARPS,0,stream>>>(d,h[L],h[L+1],tmp)
    RUN(0);RUN(1);RUN(2);RUN(3);RUN(4);RUN(5);RUN(6);
    #undef RUN
    finish_low<<<batch,128,0,stream>>>(d,tmp,obs);
    return cudaGetLastError();
}
