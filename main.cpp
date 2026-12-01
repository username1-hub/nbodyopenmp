#include <string>
#include <omp.h>
#include <cmath>
#include <vector>
#include <random>
#include <iostream>
#include <iomanip>
#include <algorithm>
#include <fstream>
#include <stdexcept>

struct Body { double x, y, vx, vy, m; };

void step(std::vector<Body>& bodies, double dt, int threads) {
    const double G = 6.67430e-11;
    const double eps2 = 1.0;
    const int n = static_cast<int>(bodies.size());
    std::vector<Body> next(n);
    #pragma omp parallel for num_threads(threads) schedule(static) default(none) shared(bodies, next, n, dt, G, eps2)
    for (int i = 0; i < n; ++i) {
        double ax = 0.0, ay = 0.0;
        for (int j = 0; j < n; ++j) {
            if (i == j) continue;
            const double dx = bodies[j].x - bodies[i].x;
            const double dy = bodies[j].y - bodies[i].y;
            const double r2 = dx*dx + dy*dy + eps2;
            const double k = G * bodies[j].m / (r2 * std::sqrt(r2));
            ax += k * dx;
            ay += k * dy;
        }
        next[i] = bodies[i];
        next[i].vx += ax * dt;
        next[i].vy += ay * dt;
        next[i].x += next[i].vx * dt;
        next[i].y += next[i].vy * dt;
    }
    bodies.swap(next);
}

int main(int argc, char** argv) {
    int n = 1000;
    int steps = 100;
    int repeats = 10;

    if (argc > 1) {
        n = std::stoi(argv[1]);
    }

    if (argc > 2) {
        steps = std::stoi(argv[2]);
    }

    if (argc > 3) {
        repeats = std::stoi(argv[3]);
    }

    if (n < 2 || steps < 1 || repeats < 1) return 1;
    const double dt = 0.01;
    omp_set_dynamic(0);
    std::mt19937 rng(1);
    std::uniform_real_distribution<double> pos(-1000,1000), vel(-1,1), mass(1e8,1e10);
    std::vector<Body> initial(n);
    for (auto& b : initial) b = {pos(rng),pos(rng),vel(rng),vel(rng),mass(rng)};
    std::vector<Body> reference;
    double baseline = 0;
    std::ofstream csv("results.csv");
    csv << "потоки,фактические потоки,время (с),ускорение\n";
    std::cout << "N=" << n << ", steps=" << steps << ", repeats=" << repeats << ", dt=" << dt << '\n';
    for (int p : {1,2,4,8}) {
        int actual = 0;
        #pragma omp parallel num_threads(p)
        {
            #pragma omp single
            actual = omp_get_num_threads();
        }
        auto warm = initial;
        step(warm,dt,p);
        std::vector<double> times;
        std::vector<Body> bodies;
        for (int r = 0; r < repeats; ++r) {
            bodies = initial;
            const double t = omp_get_wtime();
            for (int s = 0; s < steps; ++s) step(bodies,dt,p);
            times.push_back(omp_get_wtime()-t);
        }
        std::sort(times.begin(),times.end());
        double time = (times[(repeats-1)/2]+times[repeats/2])/2;
        if (p == 1) { baseline = time; reference = bodies; }
        for (int i=0;i<n;++i) {
            for (double v : {bodies[i].x,bodies[i].y,bodies[i].vx,bodies[i].vy})
                if (!std::isfinite(v)) throw std::runtime_error("Non-finite result");
        }
        double speedup = baseline/time;
        std::cout << std::fixed << std::setprecision(6) << p << " threads (actual " << actual << "): " << time << " s, speedup=" << speedup << '\n';
        csv << std::setprecision(10) << p << ',' << actual << ',' << time << ',' << speedup << '\n';
    }
    std::ofstream out("final_bodies.csv");
    out << "x,y,vx,vy,m\n" << std::setprecision(17);
    for (const auto& b : reference) out << b.x << ',' << b.y << ',' << b.vx << ',' << b.vy << ',' << b.m << '\n';
}
