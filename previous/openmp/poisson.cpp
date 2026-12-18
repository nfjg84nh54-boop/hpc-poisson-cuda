// Задача Дирихле для уравнения Пуассона -Δu = f в области D,
// метод фиктивных областей + метод сопряженных градиентов с диагональным
// предобуславливанием.
//
// Вариант 5: D - четырехугольник A(0,0), B(3,0), C(3,2), D(1,3);
// f(x,y) = 1, phi(x,y) = sin(x+y).
//
// Один исходный файл собирается в две программы:
//   без -fopenmp  -> последовательная версия;
//   с   -fopenmp  -> OpenMP-версия (число нитей - OMP_NUM_THREADS).
//
// Запуск: ./prog M N [delta] [output_file]

#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <sys/time.h>
#ifdef _OPENMP
#include <omp.h>
#endif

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
#ifdef _OPENMP
    return omp_get_wtime();
#else
    struct timeval tv;
    gettimeofday(&tv, NULL);
    return tv.tv_sec + 1e-6 * tv.tv_usec;
#endif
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

int main(int argc, char **argv)
{
    if (argc < 3) {
        std::fprintf(stderr, "usage: %s M N [delta] [output_file]\n", argv[0]);
        return 1;
    }
    const int M = std::atoi(argv[1]);
    const int N = std::atoi(argv[2]);
    const double delta = argc > 3 ? std::atof(argv[3]) : 1e-8;
    const char *out = argc > 4 ? argv[4] : NULL;

    const double h1 = (B1 - A1) / M, h2 = (B2 - A2) / N;
    const double h = h1 > h2 ? h1 : h2;
    const double eps = h * h;
    const double inv_eps2 = 1.0 / (eps * eps);
    const double ih1 = 1.0 / (h1 * h1), ih2 = 1.0 / (h2 * h2);
    const double hh = h1 * h2;

    // Сеточные функции хранятся на всей сетке (M+1)x(N+1) с нулевой
    // границей, чтобы оператор A не требовал проверок индексов.
    const int NY = N + 1;
    const size_t SZ = (size_t)(M + 1) * NY;
#define IDX(i, j) ((size_t)(i) * NY + (j))

    std::vector<double> Q(SZ, 0.0), Bv(SZ, 0.0), Dg(SZ, 1.0);
    std::vector<double> w(SZ, 0.0), r(SZ, 0.0), z(SZ, 0.0), p(SZ, 0.0), Ap(SZ, 0.0);

    double t_start = wtime();

    // Коэффициенты Q_ij, F_ij и правая часть B (с учетом граничных условий).
#pragma omp parallel for schedule(static)
    for (int i = 1; i < M; ++i) {
        double x = A1 + i * h1;
        for (int j = 1; j < N; ++j) {
            double y = A2 + j * h2;
            double cx = x, cy = y;
            double S = cell_area_in_D(x - 0.5 * h1, x + 0.5 * h1,
                                      y - 0.5 * h2, y + 0.5 * h2, &cx, &cy);
            double frac = S / hh;
            double F = frac > 0 ? frac * f_rhs(cx, cy) : 0.0;
            double q = (1.0 - frac) * inv_eps2;
            double v0 = phi(x, y);
            double b = F + q * v0;
            if (i == 1)     b += ih1 * phi(A1, y);
            if (i == M - 1) b += ih1 * phi(B1, y);
            if (j == 1)     b += ih2 * phi(x, A2);
            if (j == N - 1) b += ih2 * phi(x, B2);
            Q[IDX(i, j)] = q;
            Bv[IDX(i, j)] = b;
            Dg[IDX(i, j)] = 2.0 * ih1 + 2.0 * ih2 + q;
        }
    }

    // w(0) = 0  =>  r(0) = B,  z(0) = D^{-1} r(0),  p(1) = z(0)
    double zr = 0.0;
#pragma omp parallel for schedule(static) reduction(+:zr)
    for (int i = 1; i < M; ++i)
        for (int j = 1; j < N; ++j) {
            size_t k = IDX(i, j);
            r[k] = Bv[k];
            z[k] = r[k] / Dg[k];
            p[k] = z[k];
            zr += z[k] * r[k];
        }
    zr *= hh;

    const int max_iter = (M - 1) * (N - 1);
    int iter = 0;
    double diff = 0.0;

    while (iter < max_iter) {
        ++iter;
        // Ap = A p,  (Ap, p)
        double App = 0.0;
#pragma omp parallel for schedule(static) reduction(+:App)
        for (int i = 1; i < M; ++i)
            for (int j = 1; j < N; ++j) {
                size_t k = IDX(i, j);
                double v = -ih1 * (p[k + NY] - 2.0 * p[k] + p[k - NY])
                           - ih2 * (p[k + 1] - 2.0 * p[k] + p[k - 1])
                           + Q[k] * p[k];
                Ap[k] = v;
                App += v * p[k];
            }
        App *= hh;
        const double alpha = zr / App;

        // w += alpha p,  r -= alpha Ap,  z = D^{-1} r,  (z, r),  ||alpha p||
        double zr_new = 0.0, pp = 0.0;
#pragma omp parallel for schedule(static) reduction(+:zr_new, pp)
        for (int i = 1; i < M; ++i)
            for (int j = 1; j < N; ++j) {
                size_t k = IDX(i, j);
                w[k] += alpha * p[k];
                r[k] -= alpha * Ap[k];
                z[k] = r[k] / Dg[k];
                zr_new += z[k] * r[k];
                pp += p[k] * p[k];
            }
        zr_new *= hh;
        diff = std::fabs(alpha) * std::sqrt(pp * hh);  // ||w(k+1) - w(k)||_E
        if (diff < delta) break;

        const double beta = zr_new / zr;
        zr = zr_new;
#pragma omp parallel for schedule(static)
        for (int i = 1; i < M; ++i)
            for (int j = 1; j < N; ++j) {
                size_t k = IDX(i, j);
                p[k] = z[k] + beta * p[k];
            }
    }

    double t_solve = wtime() - t_start;

    // Граничные значения w на Г для вывода полного решения.
    for (int i = 0; i <= M; ++i) {
        w[IDX(i, 0)] = phi(A1 + i * h1, A2);
        w[IDX(i, N)] = phi(A1 + i * h1, B2);
    }
    for (int j = 0; j <= N; ++j) {
        w[IDX(0, j)] = phi(A1, A2 + j * h2);
        w[IDX(M, j)] = phi(B1, A2 + j * h2);
    }

    // ||w||_C - для контроля совпадения результатов разных версий.
    double wmax = 0.0;
    for (size_t k = 0; k < SZ; ++k)
        if (std::fabs(w[k]) > wmax) wmax = std::fabs(w[k]);

    int threads = 1;
#ifdef _OPENMP
    threads = omp_get_max_threads();
#endif
    std::printf("M=%d N=%d threads=%d delta=%g iters=%d time=%.6f "
                "last_diff=%.3e max|w|=%.6f w(1.5,1.5)=%.8f\n",
                M, N, threads, delta, iter, t_solve, diff, wmax,
                (M % 2 == 0 && N % 2 == 0) ? w[IDX(M / 2, N / 2)] : NAN);

    if (out) {
        FILE *fp = std::fopen(out, "w");
        if (!fp) { std::perror(out); return 1; }
        for (int i = 0; i <= M; ++i)
            for (int j = 0; j <= N; ++j)
                std::fprintf(fp, "%.6f %.6f %.10f\n",
                             A1 + i * h1, A2 + j * h2, w[IDX(i, j)]);
        std::fclose(fp);
    }
    return 0;
}
