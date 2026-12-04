#define CL_USE_DEPRECATED_OPENCL_1_2_APIS
#define CL_HPP_ENABLE_EXCEPTIONS
#define CL_HPP_TARGET_OPENCL_VERSION 120
#define CL_HPP_MINIMUM_OPENCL_VERSION 120

#if defined(__APPLE__) || defined(__MACOSX)
#include <OpenCL/cl.hpp>
#else
#include <CL/opencl.hpp>
#endif

#include <array>
#include <chrono>
#include <iomanip>
#include <iostream>
#include <random>
#include <sstream>
#include <string>

#include "linear-algebra.hh"
#include "reduce-scan.hh"
#include "../scan-opencl.hh"

using clock_type = std::chrono::high_resolution_clock;
using duration = clock_type::duration;
using time_point = clock_type::time_point;

double bandwidth(int n, time_point t0, time_point t1) {
    using namespace std::chrono;
    const auto dt = duration_cast<microseconds>(t1 - t0).count();
    if (dt == 0) {
        return 0;
    }
    return (n * sizeof(float) * 1e-9) / (dt * 1e-6);
}

void print(const char *name, std::array<duration, 5> dt, std::array<double, 2> bw) {
    using namespace std::chrono;
    std::cout << std::setw(19) << name;
    for (size_t i = 0; i < 5; ++i) {
        std::stringstream tmp;
        tmp << duration_cast<microseconds>(dt[i]).count() << "us";
        std::cout << std::setw(20) << tmp.str();
    }
    for (size_t i = 0; i < 2; ++i) {
        std::stringstream tmp;
        tmp << bw[i] << "GB/s";
        std::cout << std::setw(20) << tmp.str();
    }
    std::cout << '\n';
}

void print_column_names() {
    std::cout << std::setw(19) << "function";
    std::cout << std::setw(20) << "OpenMP";
    std::cout << std::setw(20) << "OpenCL total";
    std::cout << std::setw(20) << "OpenCL copy-in";
    std::cout << std::setw(20) << "OpenCL kernel";
    std::cout << std::setw(20) << "OpenCL copy-out";
    std::cout << std::setw(20) << "OpenMP bandwidth";
    std::cout << std::setw(20) << "OpenCL bandwidth";
    std::cout << '\n';
}

struct OpenCL {
    cl::Platform platform;
    cl::Device device;
    cl::Context context;
    cl::Program program;
    cl::CommandQueue queue;
};

cl::Buffer reduce_on_gpu(OpenCL &opencl, cl::Buffer input, cl_uint count) {
    cl::Kernel kernel(opencl.program, "reduce_blocks");
    do {
        const cl_uint groups = pad_to(count, 1024) / 1024;
        cl::Buffer output(opencl.context, CL_MEM_READ_WRITE, groups * sizeof(float));
        kernel.setArg(0, input);
        kernel.setArg(1, output);
        kernel.setArg(2, count);
        opencl.queue.enqueueNDRangeKernel(kernel, cl::NullRange, cl::NDRange(size_t(groups) * 128),
                                          cl::NDRange(128));
        input = output;
        count = groups;
    } while (count > 1);
    return input;
}

void profile(int n, bool scan, OpenCL &opencl) {
    auto input = random_vector<float>(n);
    Vector<float> cpu_result(input);
    Vector<float> gpu_result(scan ? n : 1);
    cl::Buffer device_input(opencl.context, CL_MEM_READ_ONLY, size_t(n) * sizeof(float));
    const auto cpu_start = clock_type::now();
    if (scan) {
        scan_inclusive(cpu_result);
    } else {
        cpu_result(0) = reduce(input);
    }
    const auto copy_in = clock_type::now();
    opencl.queue.enqueueWriteBuffer(device_input, CL_TRUE, 0, size_t(n) * sizeof(float),
                                    begin(input));
    const auto launch = clock_type::now();
    auto device_output =
        scan ? scan_on_gpu<float>(opencl, device_input, n) : reduce_on_gpu(opencl, device_input, n);
    opencl.queue.finish();
    const auto copy_out = clock_type::now();
    opencl.queue.enqueueReadBuffer(device_output, CL_TRUE, 0, gpu_result.size() * sizeof(float),
                                   begin(gpu_result));
    const auto end_time = clock_type::now();

    double sum = 0;
    for (int i = 0; i < n; ++i) {
        sum += input(i);
        if (scan || i == n - 1) {
            const float actual = gpu_result(scan ? i : 0);
            if (!(std::abs(sum - actual) <= 5e-7 * std::max(1.0, std::abs(sum)))) {
                throw std::runtime_error("OpenCL result mismatch at element " + std::to_string(i));
            }
        }
    }

    const int elements = n + gpu_result.size();
    print(scan ? "scan-inclusive" : "reduce",
          {copy_in - cpu_start, end_time - copy_in, launch - copy_in, copy_out - launch,
           end_time - copy_out},
          {bandwidth(elements, cpu_start, copy_in), bandwidth(elements, launch, copy_out)});
}

void opencl_main(OpenCL &opencl, int n) {
    print_column_names();
    profile(n, false, opencl);
    profile(n, true, opencl);
}

const std::string src = std::string("typedef float value_t;\n") + scan_source + R"(
kernel void reduce_blocks(global const float* input, global float* output, const uint count) {
    const uint lane = get_local_id(0), start = get_group_id(0)*1024;
    local float sums[128];
    float sum = 0;
    for (uint i=start+lane; i<min(start+1024,count); i+=128) {
        sum += input[i];
    }
    sums[lane] = sum;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (uint stride=64; stride>0; stride/=2) {
        if (lane<stride) { sums[lane] += sums[lane+stride]; }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (lane==0) { output[get_group_id(0)] = sums[0]; }
}
)";

int main(int argc, char **argv) {
    try {
        const int n = argc > 1 ? std::stoi(argv[1]) : 10 * 1024 * 1024;
        if (argc > 2 || n < 1 || n > 100000000) {
            throw std::invalid_argument("Expected one optional element count (1–100000000)");
        }
        std::vector<cl::Platform> platforms;
        cl::Platform::get(&platforms);
        if (platforms.empty()) {
            std::cerr << "Unable to find OpenCL platforms\n";
            return 1;
        }
        cl::Platform platform = platforms[0];
        std::clog << "Platform name: " << platform.getInfo<CL_PLATFORM_NAME>() << '\n';
        cl_context_properties properties[] = {CL_CONTEXT_PLATFORM,
                                              (cl_context_properties)platform(), 0};
        cl::Context context(CL_DEVICE_TYPE_GPU, properties);
        std::vector<cl::Device> devices = context.getInfo<CL_CONTEXT_DEVICES>();
        cl::Device device = devices[0];
        std::clog << "Device name: " << device.getInfo<CL_DEVICE_NAME>() << '\n';
        cl::Program program(context, src);
        try {
            program.build(devices);
        } catch (const cl::Error &err) {
            for (const auto &device : devices) {
                std::string log = program.getBuildInfo<CL_PROGRAM_BUILD_LOG>(device);
                std::cerr << log;
            }
            throw;
        }
        cl::CommandQueue queue(context, device);
        OpenCL opencl{platform, device, context, program, queue};
        opencl_main(opencl, n);
    } catch (const cl::Error &err) {
        std::cerr << "OpenCL error in " << err.what() << '(' << err.err() << ")\n";
        std::cerr << "Search cl.h file for error code (" << err.err()
                  << ") to understand what it means:\n";
        std::cerr << "https://github.com/KhronosGroup/OpenCL-Headers/blob/master/CL/cl.h\n";
        return 1;
    } catch (const std::exception &err) {
        std::cerr << err.what() << std::endl;
        return 1;
    }
    return 0;
}
