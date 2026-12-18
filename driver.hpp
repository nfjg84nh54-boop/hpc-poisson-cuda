#pragma once

#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <chrono>
#ifdef USE_MPI
#include <mpi.h>
#endif
#ifdef _OPENMP
#include <omp.h>
#endif
#include <algorithm>
#include <climits>

// Прямоугольник П, содержащий замыкание D.
static const double A1 = 0.0, B1 = 3.0;
static const double A2 = 0.0, B2 = 3.0;

// Вершины четырехугольника D (обход против часовой стрелки, D выпуклый).
static const int NV = 4;
#ifdef __CUDACC__
#define HD __host__ __device__
#else
#define HD
#endif

HD static double f_rhs(double, double) { return 1.0; }
HD static double phi(double x, double y) { return ::sin(x + y); }

static double wtime()
{
    using namespace std::chrono;
    return duration<double>(steady_clock::now().time_since_epoch()).count();
}

enum Phase { INIT, COEFF, START, STENCIL, UPDATE, DIRECTION, HALO, COLLECTIVE,
             PACK, H2D, D2H, REDUCE,
             FINISH, SOLVE, PHASES };

struct Result {
    int M, N, threads, dims[2], steps, limit;
    double delta, diff, center, finish_begin;
    double t[PHASES];
    size_t bytes, capacity;
};

static int parse_int(const char *arg)
{
    char *end;
    const long n = std::strtol(arg, &end, 10);
    return end != arg && !*end && n >= 0 && n <= INT_MAX ? int(n) : -1;
}

// Площадь пересечения прямоугольника [x0,x1]x[y0,y1] с D.
// Прямоугольник последовательно отсекается полуплоскостями сторон D
// (алгоритм Сазерленда-Ходжмана), площадь - по формуле Гаусса.
HD static double cell_area_in_D(double x0, double x1, double y0, double y1,
                             double *cx, double *cy)
{
    const double PX[NV] = {0.0, 3.0, 3.0, 1.0};
    const double PY[NV] = {0.0, 0.0, 2.0, 3.0};
    double bx[16], by[16], tx[16], ty[16];
    int n = 4;
    bx[0] = x0; by[0] = y0;
    bx[1] = x1; by[1] = y0;
    bx[2] = x1; by[2] = y1;
    bx[3] = x0; by[3] = y1;

    for (int e = 0; e < NV && n > 0; ++e) {
        double ax = PX[e], ay = PY[e];
        double ex = PX[(e + 1) % NV] - ax, ey = PY[(e + 1) % NV] - ay;
        int m = 0;
        for (int k = 0; k < n; ++k) {
            int k1 = (k + 1) % n;
            // s > 0 - точка слева от ребра, т.е. внутри D
            double s0 = ex * (by[k] - ay) - ey * (bx[k] - ax);
            double s1 = ex * (by[k1] - ay) - ey * (bx[k1] - ax);
            if (s0 >= 0) { tx[m] = bx[k]; ty[m] = by[k]; ++m; }
            if ((s0 >= 0) != (s1 >= 0)) {
                double t = s0 / (s0 - s1);
                tx[m] = bx[k] + t * (bx[k1] - bx[k]);
                ty[m] = by[k] + t * (by[k1] - by[k]);
                ++m;
            }
        }
        n = m;
        for (int k = 0; k < n; ++k) { bx[k] = tx[k]; by[k] = ty[k]; }
    }
    if (n < 3) return 0.0;

    double s = 0.0, sx = 0.0, sy = 0.0;
    for (int k = 0; k < n; ++k) {
        int k1 = (k + 1) % n;
        s += bx[k] * by[k1] - bx[k1] * by[k];
        sx += bx[k];
        sy += by[k];
    }
    // Среднее вершин выпуклого многоугольника лежит внутри Π_ij ∩ D.
    *cx = sx / n;
    *cy = sy / n;
    return ::fabs(0.5 * s);
}

// Разбиение одной оси на непрерывные отрезки. Первые n % d длиннее на узел.
static int length(int n, int d, int c) { return n / d + (c < n % d); }
static int offset(int n, int d, int c) { return c * (n / d) + std::min(c, n % d); }

#ifdef USE_MPI
static bool choose_grid(int m, int n, int processes, int dims[2])
{
    double best = HUGE_VAL;
    for (int dx = 1; dx <= processes; ++dx) {
        if (processes % dx != 0) continue;
        const int dy = processes / dx;
        const int min_x = m / dx, min_y = n / dy;
        const int max_x = length(m, dx, 0), max_y = length(n, dy, 0);
        if (min_x < 2 || min_y < 2 || max_x > 2 * min_y || max_y > 2 * min_x)
            continue;
        // Число граней сетки, пересекающих границы блоков.
        const double cut = double(dx - 1) * n + double(dy - 1) * m;
        if (cut < best) {
            best = cut;
            dims[0] = dx;
            dims[1] = dy;
        }
    }
    return best < HUGE_VAL;
}

#endif

struct Grid {
    int M, N, nx, ny, ox, oy;
    double h1, h2, ih1, ih2, hh, inv_eps2;
};

// Итоговые значения нужны на CPU лишь для проверки или вывода.
static int run_solver(bool output, double begin, Result &res,
                      const Grid &g, std::vector<double> &w, double &center
#ifdef USE_MPI
                      , MPI_Comm cart, const int neighbors[4]
#endif
                      );

static int solve(int argc, char **argv, int processes, int rank, double begin, Result &res)
{
#ifndef USE_MPI
    (void)processes;
#endif
    if (argc < 3 || argc > 6) {
        if (rank == 0)
            std::fprintf(stderr, "usage: %s M N [delta] [max_steps] [output_file]\n", argv[0]);
        return 1;
    }
    const int M = res.M = parse_int(argv[1]);
    const int N = res.N = parse_int(argv[2]);
    char *end = NULL;
    const double delta = res.delta = argc > 3 ? std::strtod(argv[3], &end) : 1e-8;
    const int limit = res.limit = argc > 4 ? parse_int(argv[4]) : 0;
    const char *out = argc > 5 ? argv[5] : NULL;

    if (M < 2 || N < 2 || (M + 1LL) * (N + 1LL) > INT_MAX ||
        !std::isfinite(delta) || delta <= 0.0 || (end && *end) || limit < 0) {
        if (rank == 0) std::fprintf(stderr, "Invalid grid, tolerance or step limit\n");
        return 1;
    }

    res.threads = 1;
#ifdef _OPENMP
#pragma omp parallel
    {
#pragma omp single
        res.threads = omp_get_num_threads();
    }
#ifdef USE_MPI
    int min_threads, max_threads;
    MPI_Allreduce(&res.threads, &min_threads, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
    MPI_Allreduce(&res.threads, &max_threads, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
    if (min_threads != max_threads) {
        if (rank == 0) std::fprintf(stderr, "Different OpenMP team sizes across ranks\n");
        return 1;
    }
#endif
#endif

    const double h1 = (B1 - A1) / M, h2 = (B2 - A2) / N;
    const double h = h1 > h2 ? h1 : h2;
    const double eps = h * h;
    const double inv_eps2 = 1.0 / (eps * eps);
    const double ih1 = 1.0 / (h1 * h1), ih2 = 1.0 / (h2 * h2);
    const double hh = h1 * h2;

    int *dims = res.dims;
    dims[0] = dims[1] = 1;
    int coords[2] = {0, 0};
#ifdef USE_MPI
    if (!choose_grid(M, N, processes, dims)) {
        if (rank == 0) std::fprintf(stderr, "No admissible decomposition\n");
        return 1;
    }
    MPI_Comm cart;
    int periodic[2] = {0, 0};
    MPI_Cart_create(MPI_COMM_WORLD, 2, dims, periodic, 0, &cart);
    MPI_Cart_coords(cart, rank, 2, coords);
    int xlo, xhi, ylo, yhi;
    MPI_Cart_shift(cart, 0, 1, &xlo, &xhi);
    MPI_Cart_shift(cart, 1, 1, &ylo, &yhi);
#endif
    // Разбиваем индексы 1..M и 1..N, включая верхние граничные линии.
    // Последний блок каждой оси исключает заданную границу из неизвестных.
    const int nx = length(M, dims[0], coords[0]) - (coords[0] == dims[0] - 1);
    const int ny = length(N, dims[1], coords[1]) - (coords[1] == dims[1] - 1);
    const int ox = offset(M, dims[0], coords[0]);
    const int oy = offset(N, dims[1], coords[1]);

    Grid grid = {M, N, nx, ny, ox, oy, h1, h2, ih1, ih2, hh, inv_eps2};
    std::vector<double> w;
    double center = 0;
#ifdef USE_MPI
    const int neighbors[4] = {xlo, xhi, ylo, yhi};
    int failed = run_solver(out != NULL, begin, res, grid, w, center, cart, neighbors);
#else
    int failed = run_solver(out != NULL, begin, res, grid, w, center);
#endif
    const int NY = ny + 2;

#define IDX(i, j) ((size_t)(i) * NY + (j))

#ifdef USE_MPI
    MPI_Reduce(&center, &res.center, 1, MPI_DOUBLE, MPI_SUM, 0, cart);
#else
    res.center = center;
#endif
    if (failed && rank == 0) std::fprintf(stderr, "PCG failed after %d steps\n", res.steps);
    if (out && !failed) {
        std::vector<double> full;
        if (rank == 0) {
            full.resize(size_t(M + 1) * (N + 1));
            for (int i = 1; i <= nx; ++i)
                std::copy_n(&w[IDX(i, 1)], ny, &full[size_t(i) * (N + 1) + 1]);
        }
#ifdef USE_MPI
        // Сбор блоков только для вывода файла. Входит в finish, за пределами solve.
        if (rank == 0) {
            for (int src = 1; src < processes; ++src) {
                int c[2];
                MPI_Cart_coords(cart, src, 2, c);
                const int sx = length(M, dims[0], c[0]) - (c[0] == dims[0] - 1);
                const int sy = length(N, dims[1], c[1]) - (c[1] == dims[1] - 1);
                const int ix = offset(M, dims[0], c[0]) + 1;
                const int iy = offset(N, dims[1], c[1]) + 1;
                MPI_Datatype block;
                MPI_Type_vector(sx, sy, N + 1, MPI_DOUBLE, &block);
                MPI_Type_commit(&block);
                MPI_Recv(&full[size_t(ix) * (N + 1) + iy], 1, block, src, 4,
                         cart, MPI_STATUS_IGNORE);
                MPI_Type_free(&block);
            }
        } else {
            MPI_Datatype block;
            MPI_Type_vector(nx, ny, NY, MPI_DOUBLE, &block);
            MPI_Type_commit(&block);
            MPI_Send(&w[IDX(1, 1)], 1, block, 0, 4, cart);
            MPI_Type_free(&block);
        }
#endif
        if (rank == 0) {
            FILE *fp = std::fopen(out, "w");
            if (!fp) {
                std::perror(out);
                failed = 1;
            } else {
                for (int i = 0; i <= M; ++i)
                    for (int j = 0; j <= N; ++j) {
                        const double x = A1 + i * h1, y = A2 + j * h2;
                        const double value = (i == 0 || i == M || j == 0 || j == N)
                            ? phi(x, y) : full[size_t(i) * (N + 1) + j];
                        if (std::fprintf(fp, "%.10f %.10f %.16g\n", x, y, value) < 0)
                            failed = 1;
                    }
                if (std::fclose(fp) != 0) failed = 1;
            }
        }
    }
#ifdef USE_MPI
    MPI_Bcast(&failed, 1, MPI_INT, 0, cart);
    MPI_Comm_free(&cart);
#endif
    return failed;
}

#undef IDX

int main(int argc, char **argv)
{
    const double begin = wtime();
    int processes = 1, rank = 0;
#ifdef USE_MPI
#ifdef _OPENMP
    const char *kind = "hybrid";
    int provided = MPI_THREAD_SINGLE;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);
    if (provided < MPI_THREAD_FUNNELED) {
        std::fprintf(stderr, "MPI_THREAD_FUNNELED is unavailable\n");
        MPI_Finalize();
        return 1;
    }
#else
#ifdef __CUDACC__
    const char *kind = "cuda";
#else
    const char *kind = "mpi";
#endif
    MPI_Init(&argc, &argv);
#endif
    MPI_Comm_size(MPI_COMM_WORLD, &processes);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
#elif defined(_OPENMP)
    const char *kind = "omp";
#else
    const char *kind = "seq";
#endif

    Result res = Result();
    const int status = solve(argc, argv, processes, rank, begin, res);
    // Векторы освобождены при выходе из solve. Завершение MPI измеряем на ранге 0.
    const double stats_begin = wtime();
    double *t = res.t;
    if (!status) t[FINISH] = stats_begin - res.finish_begin;
#ifdef USE_MPI
    double maxima[PHASES];
    MPI_Reduce(t, maxima, PHASES, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    t = maxima;
    MPI_Finalize();
#endif
    const double end = wtime();
    if (rank == 0 && status == 0) {
        t[FINISH] += end - stats_begin;
        std::printf("RESULT mode=%s M=%d N=%d ranks=%d threads=%d px=%d py=%d "
                    "steps=%d limit=%d delta=%.12g diff=%.12e center=%.16g "
                    "total=%.9f init=%.9f coeff=%.9f start=%.9f stencil=%.9f "
                    "update=%.9f direction=%.9f reduce=%.9f halo=%.9f collective=%.9f "
                    "pack=%.9f h2d=%.9f d2h=%.9f finish=%.9f solve=%.9f bytes=%zu capacity=%zu\n",
                    kind, res.M, res.N, processes, res.threads, res.dims[0], res.dims[1],
                    res.steps, res.limit, res.delta, res.diff,
                    res.M % 2 == 0 && res.N % 2 == 0 ? res.center : NAN,
                    end - begin, t[INIT], t[COEFF], t[START], t[STENCIL], t[UPDATE],
                    t[DIRECTION], t[REDUCE], t[HALO], t[COLLECTIVE], t[PACK], t[H2D], t[D2H],
                    t[FINISH], t[SOLVE], res.bytes, res.capacity);
    }
    return status;
}
