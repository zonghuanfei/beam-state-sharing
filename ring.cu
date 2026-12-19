// One extra full layer, not one extra bank for every layer.
// d[9*B+3] and d[9*B+4] contain output and input layer offsets.
extern "C" __global__ void rotate_plan(const int*parent,const int*prev,int*out){
    int i=threadIdx.x;
    if(i<B)out[i]=parent[i];
    if(i==0){
        out[9*B+4]=prev[9*B+3];
        out[9*B+3]=(prev[9*B+3]+18)%19;
    }
}
extern "C" __global__ void rotate_direct(float4*state,const int*d,const int*layer,
    const float4*q,const float4*k,const float*v,const float*a,const float*b,float*y){
    float4*from=state+((*layer+d[9*B+4])%19)*B*(W/4);
    float4*to=state+((*layer+d[9*B+3])%19)*B*(W/4);
    advance<1>(from,to,d,q,k,v,a,b,y);
}
