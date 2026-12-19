/*
The tail of every path is indexed by global generation, never by a lane's
current log depth. Low byte = how much of the nominal prefix is already in
the base. Middle byte = this event's write position. High byte = the next
base's offset from the fixed scheduler. Same buffer for every policy.
*/
template<int K,int mode> __device__ void plan_front(const int*p,const int*prev,int*o){
    constexpr unsigned mask=(unsigned)((1ull<<B)-1);
    const int i=threadIdx.x;
    if(i>=B)return;
    int parent=p[i];
    int depth=prev[13*B],clock=prev[13*B+1],shift=prev[13*B+3],skip=prev[13*B+5];
    int from=prev[2*B+parent], begin=prev[B+parent]>>16;
    bool fold=depth==2*K;
    int checkpoint=0, boundary=0;
    unsigned members=0;
    #pragma unroll
    for(int j=0;j<2*K;j++){
        if(j<depth){
            int z=(j+1==depth)?prev[12*B+parent]:prev[(4+j+skip)*B+parent];
            o[(4+j)*B+i]=z;
            if(j==K-1){
                checkpoint=z%B;
                if(fold){members=__match_any_sync(mask,z);boundary=K;}
            }
            if(j>=K && fold && mode>0){
                unsigned m=__match_any_sync(mask,z);
                if(mode==1 && m==members)boundary=j+1;
                if(mode==2 && __popc(members)==1)boundary=j+1;
            }
        }
    }
    int next=fold?boundary-K:begin;
    o[i]=from;o[B+i]=begin+(boundary<<8)+(next<<16);
    o[2*B+i]=fold?checkpoint:from;
    o[3*B+i]=fold && (__ffs(members)-1==i);
    o[12*B+i]=clock*B+i;
    if(i==0){
        o[13*B]=fold?K+1:depth+1;
        o[13*B+1]=(clock+1)%(2*K+1);
        o[13*B+2]=depth;
        o[13*B+3]=fold?(shift+18)%19:shift;
        o[13*B+4]=shift;
        o[13*B+5]=fold?K:0;
    }
}
#define CUT(k,m) extern "C" __global__ void pick##k##m(const int*p,const int*prev,int*o){plan_front<k,m>(p,prev,o);}
CUT(1,0) CUT(1,1) CUT(1,2)
CUT(2,0) CUT(2,1) CUT(2,2)
CUT(4,0) CUT(4,1) CUT(4,2)
extern "C" __global__ void unpack(const float4*state,const float*logs,const int*d,float4*out,const int*layer){
    int i=blockIdx.y;
    int u=blockIdx.x*128+threadIdx.x;
    int h=u/(D*32),v=u/32%D;
    float4 z=state[(d[2*B+i]+((*layer+d[13*B+3])%19)*B)*(W/4)+u];
    int depth=d[13*B],skip=d[13*B+5];
    for(int t=d[B+i]>>16;t<depth;t++){
        int entry=t==depth-1?d[12*B+i]:d[(4+skip+t)*B+i];
        z=apply_log(z,logs+(entry*H+h)*260,u%32,v);
    }
    out[i*(W/4)+u]=z;
}
extern "C" __global__ void frontier(float4 *state, float *logs,const int *d,const int *layer,
    const float4 *q,const float4*k,const float*v,const float*a,const float*b,float*y){
    int c=blockIdx.y;
    int depth=d[13*B+2];
    int lane=threadIdx.x%32;
    int row=(blockIdx.x*4+threadIdx.x/32)*R;
    int h=row/D,off=row%D;
    int src=d[c]+((*layer+d[13*B+4])%19)*B;
    int spec=d[B+c];
    int begin=spec&255;
    int end=(spec>>8)&255;
    float4 s[R];
    #pragma unroll
    for(int j=0;j<R;j++)s[j]=state[(src*H*D+row+j)*32+lane];
    #pragma unroll 1
    for(int t=begin;t<end;t++){
        const float*r=logs+(d[(4+t)*B+c]*H+h)*260;
        float4 key=((const float4*)r)[lane];
        float decay=r[256];
        #pragma unroll
        for(int j=0;j<R;j++)s[j]=inject(scaled(s[j],decay),key,r[128+off+j]);
    }
    if(d[3*B+c]){
        int dst=d[2*B+c]+((*layer+d[13*B+3])%19)*B;
        #pragma unroll
        for(int j=0;j<R;j++)state[(dst*H*D+row+j)*32+lane]=s[j];
    }
    #pragma unroll 1
    for(int t=begin>end?begin:end;t<depth;t++){
        const float*r=logs+(d[(4+t)*B+c]*H+h)*260;
        float4 key=((const float4*)r)[lane];
        float decay=r[256];
        #pragma unroll
        for(int j=0;j<R;j++)s[j]=inject(scaled(s[j],decay),key,r[128+off+j]);
    }
    int u=c*H+h;
    float *z=logs+(d[12*B+c]*H+h)*260;
    float4 key=k[u*32+lane],query=q[u*32+lane];
    float decay=a[u],beta=b[u];
    if(off==0){
        ((float4*)z)[lane]=key;
        if(lane==0)z[256]=decay;
    }
    #pragma unroll
    for(int j=0;j<R;j++){
        float4 tmp=scaled(s[j],decay);
        float diff=(v[u*D+off+j]-sum(dot4(tmp,key)))*beta;
        float4 update=inject(tmp,key,diff);
        float ans=sum(dot4(update,query));
        if(lane==0){z[128+off+j]=diff;y[u*D+off+j]=ans;}
    }
}
