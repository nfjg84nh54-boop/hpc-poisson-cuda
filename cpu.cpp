// Задача Дирихле для уравнения Пуассона -Δu = f в области D,
// метод фиктивных областей + метод сопряженных градиентов с диагональным
// предобуславливанием.
//
// Вариант 5: D - четырехугольник A(0,0), B(3,0), C(3,2), D(1,3);
// f(x,y) = 1, phi(x,y) = sin(x+y).
//
// -fopenmp и -DUSE_MPI независимо включают OpenMP и MPI.
// Запуск: ./prog M N [delta] [max_steps] [output_file]
// max_steps = 0 — до сходимости, иначе ровно max_steps итераций PCG.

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
static const double PX[NV] = {0.0, 3.0, 3.0, 1.0};
static const double PY[NV] = {0.0, 0.0, 2.0, 3.0};

static double f_rhs(double, double) { return 1.0; }
static double phi(double x, double y) { return std::sin(x + y); }

static double wtime()
{
    using namespace std::chrono;
    return duration<double>(steady_clock::now().time_since_epoch()).count();
}

enum Phase { INIT, COEFF, START, STENCIL, UPDATE, DIRECTION, HALO, COLLECTIVE,
             FINISH, SOLVE, PHASES };

struct Result {
    int M, N, threads, dims[2], steps, limit;
    double delta, diff, center, finish_begin;
    double t[PHASES];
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
static double cell_area_in_D(double x0, double x1, double y0, double y1,
                             double *cx, double *cy)
{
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
    return std::fabs(0.5 * s);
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

static int solve(int argc, char **argv, int processes, int rank, double begin, Result &res)
{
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

    // Индексы 1..nx и 1..ny принадлежат процессу, по краям лежат ореолы.
    const int NY = ny + 2;
    const size_t SZ = size_t(nx + 2) * NY;
#define IDX(i, j) ((size_t)(i) * NY + (j))

    std::vector<double> Q(SZ, 0.0), Bv(SZ, 0.0), Dg(SZ, 1.0);
    std::vector<double> w(SZ, 0.0), r(SZ, 0.0), z(SZ, 0.0), p(SZ, 0.0), Ap(SZ, 0.0);

#ifdef USE_MPI
    MPI_Datatype column;
    MPI_Type_vector(nx, 1, NY, MPI_DOUBLE, &column);
    MPI_Type_commit(&column);
    MPI_Barrier(cart);
#else
    (void)processes;
#endif
    double *t = res.t;
    const double t_start = wtime();
    t[INIT] = t_start - begin;
    double mark = t_start;

    // Коэффициенты Q_ij, F_ij и правая часть B (с учетом граничных условий).
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (int i = 1; i <= nx; ++i) {
        const int gi = ox + i;
        double x = A1 + gi * h1;
        for (int j = 1; j <= ny; ++j) {
            const int gj = oy + j;
            double y = A2 + gj * h2;
            double cx = x, cy = y;
            double S = cell_area_in_D(x - 0.5 * h1, x + 0.5 * h1,
                                      y - 0.5 * h2, y + 0.5 * h2, &cx, &cy);
            double frac = S / hh;
            double F = frac > 0 ? frac * f_rhs(cx, cy) : 0.0;
            double q = (1.0 - frac) * inv_eps2;
            double v0 = phi(x, y);
            double b = F + q * v0;
            if (gi == 1)     b += ih1 * phi(A1, y);
            if (gi == M - 1) b += ih1 * phi(B1, y);
            if (gj == 1)     b += ih2 * phi(x, A2);
            if (gj == N - 1) b += ih2 * phi(x, B2);
            Q[IDX(i, j)] = q;
            Bv[IDX(i, j)] = b;
            Dg[IDX(i, j)] = 2.0 * ih1 + 2.0 * ih2 + q;
        }
    }

    t[COEFF] = wtime() - mark;
    mark = wtime();
    // w(0) = 0  =>  r(0) = B,  z(0) = D^{-1} r(0),  p(1) = z(0)
    double zr = 0.0;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) reduction(+:zr)
#endif
    for (int i = 1; i <= nx; ++i)
        for (int j = 1; j <= ny; ++j) {
            size_t k = IDX(i, j);
            r[k] = Bv[k];
            z[k] = r[k] / Dg[k];
            p[k] = z[k];
            zr += z[k] * r[k];
        }
    t[START] = wtime() - mark;
#ifdef USE_MPI
    auto sum = [&](double *values, int count) {
        const double before = wtime();
        MPI_Allreduce(MPI_IN_PLACE, values, count, MPI_DOUBLE, MPI_SUM, cart);
        t[COLLECTIVE] += wtime() - before;
    };
    sum(&zr, 1);
#endif
    zr *= hh;

    const int max_iter = limit ? limit : (M - 1) * (N - 1);
    int iter = 0;
    double diff = 0.0;

    while (iter < max_iter) {
        ++iter;
#ifdef USE_MPI
        mark = wtime();
        // Пятиузловой шаблон требует только четыре грани, без углов.
        MPI_Sendrecv(&p[IDX(1, 1)], ny, MPI_DOUBLE, xlo, 0,
                     &p[IDX(nx + 1, 1)], ny, MPI_DOUBLE, xhi, 0, cart, MPI_STATUS_IGNORE);
        MPI_Sendrecv(&p[IDX(nx, 1)], ny, MPI_DOUBLE, xhi, 1,
                     &p[IDX(0, 1)], ny, MPI_DOUBLE, xlo, 1, cart, MPI_STATUS_IGNORE);
        MPI_Sendrecv(&p[IDX(1, 1)], 1, column, ylo, 2,
                     &p[IDX(1, ny + 1)], 1, column, yhi, 2, cart, MPI_STATUS_IGNORE);
        MPI_Sendrecv(&p[IDX(1, ny)], 1, column, yhi, 3,
                     &p[IDX(1, 0)], 1, column, ylo, 3, cart, MPI_STATUS_IGNORE);
        t[HALO] += wtime() - mark;
#endif
        mark = wtime();
        // Ap = A p,  (Ap, p)
        double App = 0.0;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) reduction(+:App)
#endif
        for (int i = 1; i <= nx; ++i)
            for (int j = 1; j <= ny; ++j) {
                size_t k = IDX(i, j);
                double v = -ih1 * (p[k + NY] - 2.0 * p[k] + p[k - NY])
                           - ih2 * (p[k + 1] - 2.0 * p[k] + p[k - 1])
                           + Q[k] * p[k];
                Ap[k] = v;
                App += v * p[k];
            }
        t[STENCIL] += wtime() - mark;
#ifdef USE_MPI
        sum(&App, 1);
#endif
        App *= hh;
        if (!(App > 0) || !std::isfinite(App) || !(zr > 0) || !std::isfinite(zr)) {
            diff = NAN;
            break;
        }
        const double alpha = zr / App;
        mark = wtime();

        // w += alpha p,  r -= alpha Ap,  z = D^{-1} r,  (z, r),  ||alpha p||
        double zr_new = 0.0, pp = 0.0;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) reduction(+:zr_new, pp)
#endif
        for (int i = 1; i <= nx; ++i)
            for (int j = 1; j <= ny; ++j) {
                size_t k = IDX(i, j);
                w[k] += alpha * p[k];
                r[k] -= alpha * Ap[k];
                z[k] = r[k] / Dg[k];
                zr_new += z[k] * r[k];
                pp += p[k] * p[k];
            }
        t[UPDATE] += wtime() - mark;
#ifdef USE_MPI
        double sums[2] = {zr_new, pp};
        sum(sums, 2);
        zr_new = sums[0];
        pp = sums[1];
#endif
        zr_new *= hh;
        diff = std::fabs(alpha) * std::sqrt(pp * hh);  // ||w(k+1) - w(k)||_E
        if (!std::isfinite(zr_new)) diff = NAN;
        if (!std::isfinite(diff) || (!limit && diff < delta) || iter == max_iter) break;

        mark = wtime();

        const double beta = zr_new / zr;
        zr = zr_new;
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
        for (int i = 1; i <= nx; ++i)
            for (int j = 1; j <= ny; ++j) {
                size_t k = IDX(i, j);
                p[k] = z[k] + beta * p[k];
            }
        t[DIRECTION] += wtime() - mark;
    }

    res.finish_begin = wtime();
    t[SOLVE] = res.finish_begin - t_start;
    res.steps = iter;
    res.diff = diff;
    double center = 0.0;
    if (M % 2 == 0 && N % 2 == 0 && ox < M / 2 && M / 2 <= ox + nx &&
        oy < N / 2 && N / 2 <= oy + ny)
        center = w[IDX(M / 2 - ox, N / 2 - oy)];
#ifdef USE_MPI
    MPI_Reduce(&center, &res.center, 1, MPI_DOUBLE, MPI_SUM, 0, cart);
    MPI_Type_free(&column);
#else
    res.center = center;
#endif
    int failed = !std::isfinite(diff) || (!limit && !(diff < delta));
    if (failed && rank == 0) std::fprintf(stderr, "PCG failed after %d steps\n", iter);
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
    const char *kind = "mpi";
    MPI_Init(&argc, &argv);
#endif
    MPI_Comm_size(MPI_COMM_WORLD, &processes);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
#elif defined(_OPENMP)
    const char *kind = "omp";
#else
    const char *kind = "seq";
#endif

    Result res = {};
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
                    "update=%.9f direction=%.9f reduce=0 halo=%.9f collective=%.9f "
                    "pack=0 h2d=0 d2h=0 finish=%.9f solve=%.9f\n",
                    kind, res.M, res.N, processes, res.threads, res.dims[0], res.dims[1],
                    res.steps, res.limit, res.delta, res.diff,
                    res.M % 2 == 0 && res.N % 2 == 0 ? res.center : NAN,
                    end - begin, t[INIT], t[COEFF], t[START], t[STENCIL], t[UPDATE],
                    t[DIRECTION], t[HALO], t[COLLECTIVE], t[FINISH], t[SOLVE]);
    }
    return status;
}
