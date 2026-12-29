#include <cuda_runtime.h>
#include <cstdio>
#ifdef _WIN32
#define EXPORT __declspec(dllexport)
#else
#define EXPORT
#endif

__global__ void continue_if_active(cudaGraphConditionalHandle handle, const int* status,
                                   unsigned jobs, unsigned* iterations) {
    __shared__ int active;
    if (threadIdx.x==0) active=0;
    __syncthreads();
    for (unsigned j=threadIdx.x;j<jobs;j+=blockDim.x)
        if (status[10*j]>=0) atomicOr(&active,1);
    __syncthreads();
    if (threadIdx.x==0) cudaGraphSetConditional(handle,active && ++*iterations<256);
}

extern "C" EXPORT int run_while(cudaGraph_t policy_step,const int* status,unsigned jobs,
                                unsigned* iterations,cudaStream_t stream) {
    cudaGraph_t graph=nullptr;
    cudaGraphExec_t exec=nullptr;
    cudaError_t result=cudaGraphCreate(&graph,0);
    if (result!=cudaSuccess) return result;
    cudaGraphConditionalHandle handle;
    cudaGraphNode_t loop, step, test;
    cudaGraphNodeParams params{};
    cudaKernelNodeParams predicate{};
    void* args[]={&handle,&status,&jobs,&iterations};
    #define RUN(op) do { fprintf(stderr,"graph: %s\n",#op); fflush(stderr); if ((result=(op))!=cudaSuccess) goto done; } while(0)
    RUN(cudaGraphConditionalHandleCreate(&handle,graph,1,cudaGraphCondAssignDefault));
    params.type=cudaGraphNodeTypeConditional;
    params.conditional.handle=handle;
    params.conditional.type=cudaGraphCondTypeWhile;
    params.conditional.size=1;
    RUN(cudaGraphAddNode(&loop,graph,nullptr,nullptr,0,&params));
    if (!params.conditional.phGraph_out || !*params.conditional.phGraph_out) { result=cudaErrorInvalidValue;goto done; }
    RUN(cudaGraphAddChildGraphNode(&step,params.conditional.phGraph_out[0],nullptr,0,policy_step));
    predicate.func=(void*)continue_if_active;
    predicate.gridDim=dim3(1);
    predicate.blockDim=dim3(128);
    predicate.kernelParams=args;
    RUN(cudaGraphAddKernelNode(&test,params.conditional.phGraph_out[0],&step,1,&predicate));
    RUN(cudaGraphInstantiate(&exec,graph,0));
    RUN(cudaGraphLaunch(exec,stream));
    RUN(cudaStreamSynchronize(stream));
done:
    if (exec) cudaGraphExecDestroy(exec);
    cudaGraphDestroy(graph);
    return result;
}
