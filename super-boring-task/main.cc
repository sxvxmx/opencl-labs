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
#include <cstdlib>
#include <chrono>
#include <iomanip>
#include <iostream>
#include <random>
#include <sstream>
#include <string>

#include "linear-algebra.hh"

using clock_type = std::chrono::high_resolution_clock;
using duration = clock_type::duration;
using time_point = clock_type::time_point;

double bandwidth(size_t n, time_point t0, time_point t1) {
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

void profile_vector_times_vector(int n, OpenCL &opencl) {
    auto a = random_vector<float>(n);
    auto b = random_vector<float>(n);
    Vector<float> result(n), expected_result(n);
    opencl.queue.flush();
    cl::Kernel kernel(opencl.program, "vector_times_vector");
    auto t0 = clock_type::now();
    vector_times_vector(a, b, expected_result);
    auto t1 = clock_type::now();
    cl::Buffer d_a(opencl.queue, begin(a), end(a), true);
    cl::Buffer d_b(opencl.queue, begin(b), end(b), true);
    cl::Buffer d_result(opencl.context, CL_MEM_READ_WRITE, result.size() * sizeof(float));
    kernel.setArg(0, d_a);
    kernel.setArg(1, d_b);
    kernel.setArg(2, d_result);
    opencl.queue.flush();
    auto t2 = clock_type::now();
    opencl.queue.enqueueNDRangeKernel(kernel, cl::NullRange, cl::NDRange(n), cl::NullRange);
    opencl.queue.finish();
    auto t3 = clock_type::now();
    cl::copy(opencl.queue, d_result, begin(result), end(result));
    auto t4 = clock_type::now();
    verify_vector(expected_result, result);
    print("vector-times-vector", {t1 - t0, t4 - t1, t2 - t1, t3 - t2, t4 - t3},
          {bandwidth(n + n + n, t0, t1), bandwidth(n + n + n, t2, t3)});
}

void verify_products(const float *expected, const Vector<float> &result, const char *kernel_name) {
    for (size_t i = 0; i < result.size(); ++i) {
        const float tolerance = 5e-6f * std::max(1.0f, std::abs(expected[i]));
        if (!(std::abs(result[i] - expected[i]) <= tolerance)) {
            throw std::runtime_error(std::string(kernel_name) + ": mismatch at " +
                                     std::to_string(i));
        }
    }
}

void profile_matrix_times_vector(int n, OpenCL &opencl) {
    const size_t elements = size_t(n) * n;
    const size_t matrix_bytes = elements * sizeof(float);
    const size_t vector_bytes = size_t(n) * sizeof(float);
    auto x = random_vector<float>(n);
    Vector<float> expected(n), result(n);
    auto prng = make_prng();
    std::uniform_real_distribution<float> distribution(0, 1);

    cl::Buffer staging(opencl.context, CL_MEM_ALLOC_HOST_PTR | CL_MEM_READ_ONLY, matrix_bytes);
    cl::Buffer d_a(opencl.context, CL_MEM_READ_ONLY, matrix_bytes);
    cl::Buffer d_x(opencl.context, CL_MEM_READ_ONLY, vector_bytes);
    cl::Buffer d_result(opencl.context, CL_MEM_WRITE_ONLY, vector_bytes);
    cl::Kernel kernel(opencl.program, "matrix_times_vector");
    kernel.setArg(0, d_a);
    kernel.setArg(1, d_x);
    kernel.setArg(2, d_result);
    kernel.setArg(3, n);

    auto *a = static_cast<float *>(opencl.queue.enqueueMapBuffer(
        staging, CL_TRUE, CL_MAP_READ | CL_MAP_WRITE, 0, matrix_bytes));
    for (size_t i = 0; i < elements; ++i) {
        a[i] = distribution(prng);
    }

    const auto cpu_start = clock_type::now();
    matrix_times_vector(a, n, n, x, expected);
    const auto copy_in = clock_type::now();
    opencl.queue.enqueueUnmapMemObject(staging, a);
    opencl.queue.enqueueCopyBuffer(staging, d_a, 0, 0, matrix_bytes);
    opencl.queue.enqueueWriteBuffer(d_x, CL_TRUE, 0, vector_bytes, begin(x));
    const auto launch = clock_type::now();
    opencl.queue.enqueueNDRangeKernel(kernel, cl::NullRange, cl::NDRange(size_t(n) * 256),
                                      cl::NDRange(256));
    opencl.queue.finish();
    const auto copy_out = clock_type::now();
    opencl.queue.enqueueReadBuffer(d_result, CL_TRUE, 0, vector_bytes, begin(result));
    const auto end_time = clock_type::now();

    verify_products(begin(expected), result, "matrix_times_vector");
    print("matrix-times-vector",
          {copy_in - cpu_start, end_time - copy_in, launch - copy_in, copy_out - launch,
           end_time - copy_out},
          {bandwidth(elements + 2 * n, cpu_start, copy_in),
           bandwidth(elements + 2 * n, launch, copy_out)});
}

void profile_matrix_times_matrix(int n, OpenCL &opencl) {
    auto a = random_matrix<float>(n, n);
    auto b = random_matrix<float>(n, n);
    Matrix<float> expected(n, n);
    Vector<float> result(a.size());
    const size_t bytes = a.size() * sizeof(float);
    cl::Kernel kernel(opencl.program, "matrix_times_matrix");
    cl::Buffer d_a(opencl.context, CL_MEM_READ_ONLY, bytes);
    cl::Buffer d_b(opencl.context, CL_MEM_READ_ONLY, bytes);
    cl::Buffer d_result(opencl.context, CL_MEM_WRITE_ONLY, bytes);
    kernel.setArg(0, d_a);
    kernel.setArg(1, d_b);
    kernel.setArg(2, d_result);
    kernel.setArg(3, n);

    const auto cpu_start = clock_type::now();
    matrix_times_matrix(a, b, expected);
    const auto copy_in = clock_type::now();
    opencl.queue.enqueueWriteBuffer(d_a, CL_FALSE, 0, bytes, begin(a));
    opencl.queue.enqueueWriteBuffer(d_b, CL_TRUE, 0, bytes, begin(b));
    const auto launch = clock_type::now();
    const size_t padded = (size_t(n) + 15) / 16 * 16;
    opencl.queue.enqueueNDRangeKernel(kernel, cl::NullRange, cl::NDRange(padded, padded),
                                      cl::NDRange(16, 16));
    opencl.queue.finish();
    const auto copy_out = clock_type::now();
    opencl.queue.enqueueReadBuffer(d_result, CL_TRUE, 0, bytes, begin(result));
    const auto end_time = clock_type::now();

    verify_products(begin(expected), result, "matrix_times_matrix");
    print("matrix-times-matrix",
          {copy_in - cpu_start, end_time - copy_in, launch - copy_in, copy_out - launch,
           end_time - copy_out},
          {bandwidth(3 * a.size(), cpu_start, copy_in), bandwidth(3 * a.size(), launch, copy_out)});
}

void opencl_main(OpenCL &opencl, int vector_order, int matrix_order) {
    print_column_names();
    profile_vector_times_vector(1024 * 1024 * 10, opencl);
    profile_matrix_times_vector(vector_order, opencl);
    profile_matrix_times_matrix(matrix_order, opencl);
}

const std::string src = R"(
kernel void vector_times_vector(global float* a,
                                global float* b,
                                global float* result) {
    const int i = get_global_id(0);
    result[i] = a[i] * b[i];
}

kernel void matrix_times_vector(global const float* a,
                                global const float* b,
                                global float* result, int n) {
    const int row = get_group_id(0);
    const int lane = get_local_id(0);
    local float sums[256];
    float sum = 0;
    for (int j=lane; j<n; j+=256) {
        sum = fma(a[(size_t)row*n+j], b[j], sum);
    }
    sums[lane] = sum;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int stride=128; stride>0; stride/=2) {
        if (lane<stride) { sums[lane] += sums[lane+stride]; }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (lane==0) { result[row] = sums[0]; }
}

kernel void matrix_times_matrix(global const float* a,
                                global const float* b,
                                global float* result, int n) {
    const int col = get_global_id(0), row = get_global_id(1);
    const int x = get_local_id(0), y = get_local_id(1);
    local float a_tile[16][16], b_tile[16][16];
    float sum = 0;
    for (int base=0; base<n; base+=16) {
        a_tile[y][x] = row<n && base+x<n ? a[(size_t)row*n+base+x] : 0;
        b_tile[y][x] = col<n && base+y<n ? b[(size_t)(base+y)*n+col] : 0;
        barrier(CLK_LOCAL_MEM_FENCE);
        for (int k=0; k<16; ++k) { sum = fma(a_tile[y][k], b_tile[k][x], sum); }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (row<n && col<n) { result[(size_t)row*n+col] = sum; }
}
)";

int main(int argc, char **argv) {
    try {
        const int vector_order = argc > 1 ? std::stoi(argv[1]) : 10240;
        const int matrix_order = argc > 2 ? std::stoi(argv[2]) : 1024;
        if (argc > 3 || vector_order < 1 || matrix_order < 1 || vector_order > 46340 ||
            matrix_order > 46340) {
            throw std::invalid_argument(
                "Usage: super-boring-task [matrix-vector order] [matrix-matrix order]");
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
        opencl_main(opencl, vector_order, matrix_order);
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
