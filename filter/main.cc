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

#include "filter.hh"
#include "linear-algebra.hh"
#include "reduce-scan.hh"
#include "../scan-opencl.hh"

using clock_type = std::chrono::high_resolution_clock;
using duration = clock_type::duration;
using time_point = clock_type::time_point;

void print(const char *name, std::array<duration, 5> dt) {
    using namespace std::chrono;
    std::cout << std::setw(19) << name;
    for (size_t i = 0; i < 5; ++i) {
        std::stringstream tmp;
        tmp << duration_cast<microseconds>(dt[i]).count() << "us";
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
    std::cout << '\n';
}

struct OpenCL {
    cl::Platform platform;
    cl::Device device;
    cl::Context context;
    cl::Program program;
    cl::CommandQueue queue;
};

void profile_filter(int n, OpenCL &opencl) {
    auto input = random_std_vector<float>(n);
    std::vector<float> result, expected;
    expected.reserve(n);
    const auto size = size_t(n) * sizeof(float);
    cl::Buffer device_input(opencl.context, CL_MEM_READ_ONLY, size);
    cl::Buffer flags(opencl.context, CL_MEM_READ_WRITE, size_t(n) * sizeof(cl_uint));
    cl::Buffer device_output(opencl.context, CL_MEM_WRITE_ONLY, size);
    cl::Kernel mark(opencl.program, "mark_positive");
    cl::Kernel scatter(opencl.program, "scatter_positive");
    mark.setArg(0, device_input);
    mark.setArg(1, flags);
    mark.setArg(2, n);

    const auto cpu_start = clock_type::now();
    filter(input, expected, [](float x) { return x > 0; });
    const auto copy_in = clock_type::now();
    opencl.queue.enqueueWriteBuffer(device_input, CL_TRUE, 0, size, input.data());
    const auto launch = clock_type::now();
    opencl.queue.enqueueNDRangeKernel(mark, cl::NullRange, cl::NDRange(pad_to(n, 128)),
                                      cl::NDRange(128));
    auto indices = scan_on_gpu<cl_uint>(opencl, flags, n);
    scatter.setArg(0, device_input);
    scatter.setArg(1, indices);
    scatter.setArg(2, device_output);
    scatter.setArg(3, n);
    opencl.queue.enqueueNDRangeKernel(scatter, cl::NullRange, cl::NDRange(pad_to(n, 128)),
                                      cl::NDRange(128));
    opencl.queue.finish();
    const auto copy_out = clock_type::now();
    cl_uint count = 0;
    opencl.queue.enqueueReadBuffer(indices, CL_TRUE, size_t(n - 1) * sizeof(count), sizeof(count),
                                   &count);
    if (count > cl_uint(n)) {
        throw std::runtime_error("Invalid compacted length");
    }
    result.resize(count);
    if (count > 0) {
        opencl.queue.enqueueReadBuffer(device_output, CL_TRUE, 0, count * sizeof(float),
                                       result.data());
    }
    const auto end_time = clock_type::now();
    verify_vector(expected, result, 0.0f);
    print("filter", {copy_in - cpu_start, end_time - copy_in, launch - copy_in, copy_out - launch,
                     end_time - copy_out});
}

void opencl_main(OpenCL &opencl, int n) {
    print_column_names();
    profile_filter(n, opencl);
}

const std::string src = std::string("typedef uint value_t;\n") + scan_source + R"(
kernel void mark_positive(global const float* input, global uint* flags, const int count) {
    const int i = get_global_id(0);
    if (i<count) { flags[i] = input[i]>0; }
}
kernel void scatter_positive(global const float* input, global const uint* indices,
                             global float* output, const int count) {
    const int i = get_global_id(0);
    if (i<count && input[i]>0) { output[indices[i]-1] = input[i]; }
}
)";

int main(int argc, char **argv) {
    try {
        const int n = argc > 1 ? std::stoi(argv[1]) : 1024 * 1024;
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
