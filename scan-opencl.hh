#ifndef SCAN_OPENCL_HH
#define SCAN_OPENCL_HH

inline constexpr const char *scan_source = R"(
#define LANES 128
#define BLOCK (2*LANES)

kernel void scan_blocks(global const value_t* input, global value_t* output,
                        global value_t* totals, const uint count) {
    local value_t scan[BLOCK];
    const uint lane = get_local_id(0);
    const uint start = get_group_id(0)*BLOCK;
    const uint a = 2*lane, b = a+1;
    const value_t va = start+a<count ? input[start+a] : 0;
    const value_t vb = start+b<count ? input[start+b] : 0;
    scan[a] = va;
    scan[b] = vb;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (uint stride=1; stride<BLOCK; stride*=2) {
        const uint i = (lane+1)*2*stride-1;
        if (i<BLOCK) { scan[i] += scan[i-stride]; }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (lane==0) {
        totals[get_group_id(0)] = scan[BLOCK-1];
        scan[BLOCK-1] = 0;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    for (uint stride=LANES; stride>0; stride/=2) {
        const uint i = (lane+1)*2*stride-1;
        if (i<BLOCK) {
            const value_t left = scan[i-stride];
            scan[i-stride] = scan[i];
            scan[i] += left;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (start+a<count) { output[start+a] = scan[a]+va; }
    if (start+b<count) { output[start+b] = scan[b]+vb; }
}

kernel void add_offsets(global value_t* output, global const value_t* scanned_totals,
                        const uint count) {
    const uint i = get_global_id(0), block = i/BLOCK;
    if (i<count && block>0) { output[i] += scanned_totals[block-1]; }
}
)";

constexpr cl_uint scan_lanes = 128;
constexpr cl_uint scan_block = 2 * scan_lanes;

inline size_t pad_to(size_t count, size_t multiple) {
    return (count + multiple - 1) / multiple * multiple;
}

template <class T, class OpenCL>
cl::Buffer scan_on_gpu(OpenCL &opencl, const cl::Buffer &input, cl_uint count) {
    const cl_uint groups = pad_to(count, scan_block) / scan_block;
    cl::Buffer output(opencl.context, CL_MEM_READ_WRITE, size_t(count) * sizeof(T));
    cl::Buffer totals(opencl.context, CL_MEM_READ_WRITE, size_t(groups) * sizeof(T));
    cl::Kernel scan(opencl.program, "scan_blocks");
    scan.setArg(0, input);
    scan.setArg(1, output);
    scan.setArg(2, totals);
    scan.setArg(3, count);
    opencl.queue.enqueueNDRangeKernel(scan, cl::NullRange, cl::NDRange(size_t(groups) * scan_lanes),
                                      cl::NDRange(scan_lanes));
    if (groups > 1) {
        auto scanned_totals = scan_on_gpu<T>(opencl, totals, groups);
        cl::Kernel add(opencl.program, "add_offsets");
        add.setArg(0, output);
        add.setArg(1, scanned_totals);
        add.setArg(2, count);
        opencl.queue.enqueueNDRangeKernel(
            add, cl::NullRange, cl::NDRange(pad_to(count, scan_lanes)), cl::NDRange(scan_lanes));
    }
    return output;
}
#endif
