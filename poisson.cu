// Вариант 5. Один MPI-процесс на GPU. Все большие векторы остаются на устройстве.
#include <cuda_runtime.h>
#include "driver.hpp"

static void check_cuda(cudaError_t status, const char *expr, int line)
{
    if (status == cudaSuccess) return;
    int rank;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    std::fprintf(stderr, "rank %d, poisson.cu:%d: %s: %s\n",
                 rank, line, expr, cudaGetErrorString(status));
    MPI_Abort(MPI_COMM_WORLD, 2);
}
#define CUDA(expr) check_cuda((expr), #expr, __LINE__)

static const int THREADS = 256;
struct Fields {
    double *q, *diag, *w, *r, *z, *p, *ap;
};

// Последовательные номера нитей соответствуют соседним узлам по y.
__device__ static int index_of(int id, int ny)
{
    return id + 2 * (id / ny) + ny + 3;
}

__global__ void coefficients(Grid g, Fields a)
{
    for (unsigned id = blockIdx.x * blockDim.x + threadIdx.x; id < g.nx * g.ny;
         id += gridDim.x * blockDim.x) {
        const int gi = g.ox + id / g.ny + 1, gj = g.oy + id % g.ny + 1;
        const double x = gi * g.h1, y = gj * g.h2;
        double cx = x, cy = y;
        const double area = cell_area_in_D(x - 0.5*g.h1, x + 0.5*g.h1,
                                           y - 0.5*g.h2, y + 0.5*g.h2, &cx, &cy);
        const double frac = area / g.hh;
        const double q = (1.0 - frac) * g.inv_eps2;
        double b = frac * f_rhs(cx, cy) + q * phi(x, y);
        if (gi == 1)       b += g.ih1 * phi(A1, y);
        if (gi == g.M - 1) b += g.ih1 * phi(B1, y);
        if (gj == 1)       b += g.ih2 * phi(x, A2);
        if (gj == g.N - 1) b += g.ih2 * phi(x, B2);
        const int k = index_of(id, g.ny);
        a.q[k] = q;
        a.diag[k] = 2.0 * g.ih1 + 2.0 * g.ih2 + q;
        a.r[k] = b;  // w(0) = 0, отдельный массив B больше не нужен.
    }
}

// Ровно одна пара чисел на warp. Даже нити без узлов передают нули.
// Данные между warp передаются через глобальную память и границу запуска.
__device__ static void warp_sum(double x, double y, double2 *out)
{
    for (int d = 16; d != 0; d >>= 1) {
        x += __shfl_down_sync(0xffffffffu, x, d);
        y += __shfl_down_sync(0xffffffffu, y, d);
    }
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid % 32 == 0) out[tid / 32] = make_double2(x, y);
}

__global__ void start_pcg(Grid g, Fields a, double2 *partial)
{
    double zr = 0;
    for (unsigned id = blockIdx.x * blockDim.x + threadIdx.x; id < g.nx * g.ny;
         id += gridDim.x * blockDim.x) {
        const int k = index_of(id, g.ny);
        const double z = a.r[k] / a.diag[k];
        a.z[k] = a.p[k] = z;
        zr += z * a.r[k];
    }
    warp_sum(zr, 0, partial);
}

__global__ void stencil(Grid g, Fields a, double2 *partial)
{
    double app = 0;
    const int pitch = g.ny + 2;
    const double *p = a.p;
    for (unsigned id = blockIdx.x * blockDim.x + threadIdx.x; id < g.nx * g.ny;
         id += gridDim.x * blockDim.x) {
        const int k = index_of(id, g.ny);
        const double v = -g.ih1 * (p[k + pitch] - 2.0*p[k] + p[k - pitch])
                         -g.ih2 * (p[k + 1] - 2.0*p[k] + p[k - 1]) + a.q[k]*p[k];
        a.ap[k] = v;
        app += v * p[k];
    }
    warp_sum(app, 0, partial);
}

__global__ void update(Grid g, Fields a, double alpha, double2 *partial)
{
    double zr = 0, pp = 0;
    for (unsigned id = blockIdx.x * blockDim.x + threadIdx.x; id < g.nx * g.ny;
         id += gridDim.x * blockDim.x) {
        const int k = index_of(id, g.ny);
        const double p = a.p[k], r = a.r[k] - alpha * a.ap[k];
        const double z = r / a.diag[k];
        a.w[k] += alpha * p;
        a.r[k] = r;
        a.z[k] = z;
        zr += z * r;
        pp += p * p;
    }
    warp_sum(zr, pp, partial);
}

__global__ void direction(Grid g, Fields a, double beta)
{
    for (unsigned id = blockIdx.x * blockDim.x + threadIdx.x; id < g.nx * g.ny;
         id += gridDim.x * blockDim.x) {
        const int k = index_of(id, g.ny);
        a.p[k] = a.z[k] + beta * a.p[k];
    }
}

__global__ void reduce_pairs(const double2 *in, int count, double2 *out)
{
    double x = 0, y = 0;
    for (int k = blockIdx.x * blockDim.x + threadIdx.x; k < count;
         k += blockDim.x * gridDim.x) {
        x += in[k].x;
        y += in[k].y;
    }
    warp_sum(x, y, out);
}

static void kernel_done(double begin, double &time)
{
    CUDA(cudaGetLastError());
    CUDA(cudaDeviceSynchronize());
    time += wtime() - begin;
}

static double2 global_sum(double2 *src, double2 *tmp, int count, int components,
                          MPI_Comm cart, double *t)
{
    const double begin = wtime();
    while (count > 1) {
        const int blocks = (count + THREADS - 1) / THREADS;
        const int threads = count <= 32 ? 32 : THREADS;
        reduce_pairs<<<blocks, threads>>>(src, count, tmp);
        CUDA(cudaGetLastError());
        count = blocks * threads / 32;
        std::swap(src, tmp);
    }
    kernel_done(begin, t[REDUCE]);
    double sums[2] = {0, 0};
    double mark = wtime();
    CUDA(cudaMemcpy(sums, src, components * sizeof(double), cudaMemcpyDeviceToHost));
    t[D2H] += wtime() - mark;
    mark = wtime();
    MPI_Allreduce(MPI_IN_PLACE, sums, components, MPI_DOUBLE, MPI_SUM, cart);
    t[COLLECTIVE] += wtime() - mark;
    return make_double2(sums[0], sums[1]);
}

// Четыре отрезка в порядке -x, +x, -y, +y. Внешние грани имеют длину 0.
struct Faces {
    int offsets[5];
    double *device, *send, *recv;
};

template<bool unpack>
__global__ void faces(Grid g, double *p, Faces f)
{
    const int k = blockDim.x * blockIdx.x + threadIdx.x;
    if (k >= f.offsets[4]) return;
    int side = 0;
    while (k >= f.offsets[side + 1]) ++side;
    const int u = 1 + k - f.offsets[side];
    const int ilo = unpack ? 0 : 1;
    const int i = side == 0 ? ilo : side == 1 ? g.nx + 1 - ilo : u;
    const int j = side == 2 ? ilo : side == 3 ? g.ny + 1 - ilo : u;
    const int pos = i * (g.ny + 2) + j;
    if (unpack) p[pos] = f.device[k];
    else f.device[k] = p[pos];
}

static void exchange(Grid g, double *p, Faces f, const int *neighbors,
                     MPI_Comm cart, double *t)
{
    const int count = f.offsets[4];
    if (!count) return;
    const int blocks = (count + THREADS - 1) / THREADS;
    const size_t bytes = count * sizeof(double);
    double mark = wtime();
    faces<false><<<blocks, THREADS>>>(g, p, f);
    kernel_done(mark, t[PACK]);
    mark = wtime();
    CUDA(cudaMemcpy(f.send, f.device, bytes, cudaMemcpyDeviceToHost));
    t[D2H] += wtime() - mark;
    mark = wtime();
    for (int s = 0; s < 4; ++s) {
        const int d = s ^ 1;
        const int ns = f.offsets[s + 1] - f.offsets[s];
        const int nr = f.offsets[d + 1] - f.offsets[d];
        if (ns || nr)
            MPI_Sendrecv(f.send + f.offsets[s], ns, MPI_DOUBLE, neighbors[s], s,
                         f.recv + f.offsets[d], nr, MPI_DOUBLE, neighbors[d], s,
                         cart, MPI_STATUS_IGNORE);
    }
    t[HALO] += wtime() - mark;
    mark = wtime();
    CUDA(cudaMemcpy(f.device, f.recv, bytes, cudaMemcpyHostToDevice));
    t[H2D] += wtime() - mark;
    mark = wtime();
    faces<true><<<blocks, THREADS>>>(g, p, f);
    kernel_done(mark, t[PACK]);
}

static void select_device(MPI_Comm cart, Result &res)
{
    int rank, local, nlocal, visible;
    MPI_Comm node;
    MPI_Comm_rank(cart, &rank);
    MPI_Comm_split_type(cart, MPI_COMM_TYPE_SHARED, rank, MPI_INFO_NULL, &node);
    MPI_Comm_rank(node, &local);
    MPI_Comm_size(node, &nlocal);
    CUDA(cudaGetDeviceCount(&visible));
    // Планировщик может показывать процессу только его собственный GPU.
    const int device = visible == 1 ? 0 : local;
    if (device >= visible) {
        std::fprintf(stderr, "rank %d: insufficient visible CUDA devices\n", rank);
        MPI_Abort(cart, 3);
    }
    char bus[32] = {};
    CUDA(cudaDeviceGetPCIBusId(bus, sizeof(bus), device));
    std::vector<char> ids(nlocal * sizeof(bus));
    MPI_Allgather(bus, sizeof(bus), MPI_CHAR, ids.data(), sizeof(bus), MPI_CHAR, node);
    for (int i = 0; i < local; ++i)
        if (std::equal(bus, bus + sizeof(bus), ids.data() + i * sizeof(bus))) {
            std::fprintf(stderr, "Two local ranks share GPU %s\n", bus);
            MPI_Abort(cart, 3);
        }
    MPI_Comm_free(&node);
    CUDA(cudaSetDevice(device));
    cudaDeviceProp props;
    CUDA(cudaGetDeviceProperties(&props, device));
    res.capacity = props.totalGlobalMem;
    std::printf("GPU rank=%d device=%d pci=%s name=%s cc=%d.%d capacity=%zu\n",
                rank, device, bus, props.name, props.major, props.minor, res.capacity);
}

static int run_solver(bool output, double begin, Result &res, const Grid &g,
                      std::vector<double> &w, double &center, MPI_Comm cart,
                      const int neighbors[4])
{
    select_device(cart, res);
    const int blocks = std::min(8192, 1 + (g.nx * g.ny - 1) / THREADS);
    const int count = blocks * THREADS / 32;
    const size_t size = size_t(g.nx + 2) * (g.ny + 2);
    double *storage;
    CUDA(cudaMalloc(&storage, 7 * size * sizeof(double)));
    Fields a = {storage, storage + size, storage + 2*size, storage + 3*size,
                storage + 4*size, storage + 5*size, storage + 6*size};
    CUDA(cudaMemset(a.w, 0, size * sizeof(double)));
    CUDA(cudaMemset(a.p, 0, size * sizeof(double)));  // нулевые внешние ореолы
    double2 *partial, *tmp;
    CUDA(cudaMalloc(&partial, count * sizeof(double2)));
    CUDA(cudaMalloc(&tmp, count * sizeof(double2)));
    Faces f = Faces();
    for (int i = 0; i < 4; ++i)
        f.offsets[i+1] = f.offsets[i] + (neighbors[i] == MPI_PROC_NULL ? 0 :
                                        (i < 2 ? g.ny : g.nx));
    const size_t bytes = f.offsets[4] * sizeof(double);
    if (bytes) {
        CUDA(cudaMalloc(&f.device, bytes));
        CUDA(cudaMallocHost(&f.send, bytes));
        CUDA(cudaMallocHost(&f.recv, bytes));
    }
    res.bytes = 7 * size * sizeof(double) + 2 * count * sizeof(double2) + bytes;
    CUDA(cudaDeviceSynchronize());
    MPI_Barrier(cart);
    double *t = res.t;
    const double solve_begin = wtime();
    t[INIT] = solve_begin - begin;
    coefficients<<<blocks, THREADS>>>(g, a);
    kernel_done(solve_begin, t[COEFF]);
    double mark = wtime();
    start_pcg<<<blocks, THREADS>>>(g, a, partial);
    kernel_done(mark, t[START]);
    double zr = global_sum(partial, tmp, count, 1, cart, t).x * g.hh;

    const int max_steps = res.limit ? res.limit : (g.M - 1) * (g.N - 1);
    while (res.steps < max_steps) {
        ++res.steps;
        exchange(g, a.p, f, neighbors, cart, t);
        mark = wtime();
        stencil<<<blocks, THREADS>>>(g, a, partial);
        kernel_done(mark, t[STENCIL]);
        const double app = global_sum(partial, tmp, count, 1, cart, t).x * g.hh;
        if (!(app > 0) || !std::isfinite(app) || !(zr > 0) || !std::isfinite(zr)) {
            res.diff = NAN;
            break;
        }
        const double alpha = zr / app;
        mark = wtime();
        update<<<blocks, THREADS>>>(g, a, alpha, partial);
        kernel_done(mark, t[UPDATE]);
        const double2 sums = global_sum(partial, tmp, count, 2, cart, t);
        const double next = sums.x * g.hh;
        res.diff = std::fabs(alpha) * std::sqrt(sums.y * g.hh);
        if (!std::isfinite(next)) res.diff = NAN;
        if (!std::isfinite(res.diff) || (!res.limit && res.diff < res.delta)
            || res.steps == max_steps) break;
        mark = wtime();
        direction<<<blocks, THREADS>>>(g, a, next / zr);
        kernel_done(mark, t[DIRECTION]);
        zr = next;
    }
    res.finish_begin = wtime();
    t[SOLVE] = res.finish_begin - solve_begin;
    if (output) {
        w.resize(size);
        mark = wtime();
        CUDA(cudaMemcpy(w.data(), a.w, size * sizeof(double), cudaMemcpyDeviceToHost));
        t[D2H] += wtime() - mark;
    }
    const int ic = g.M/2 - g.ox, jc = g.N/2 - g.oy;
    if (!(g.M % 2 || g.N % 2) && ic > 0 && ic <= g.nx && jc > 0 && jc <= g.ny) {
        const int pos = ic * (g.ny + 2) + jc;
        if (output) center = w[pos];
        else {
            mark = wtime();
            CUDA(cudaMemcpy(&center, a.w + pos, sizeof(double), cudaMemcpyDeviceToHost));
            t[D2H] += wtime() - mark;
        }
    }
    if (bytes) {
        CUDA(cudaFreeHost(f.recv));
        CUDA(cudaFreeHost(f.send));
        CUDA(cudaFree(f.device));
    }
    CUDA(cudaFree(tmp));
    CUDA(cudaFree(partial));
    CUDA(cudaFree(storage));
    return !std::isfinite(res.diff) || (!res.limit && !(res.diff < res.delta));
}
