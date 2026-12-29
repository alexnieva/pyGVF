// gvflib_run.cpp - run Caramiaux's GVFlib (C++, from the ofxGVF repository) on recorded
// takes, for comparison with pyGVF. GVFlib's source is not modified; this wrapper only sets
// its parameters and seeds its random generators (which GVFlib otherwise seeds from the
// hardware), so that runs can be repeated.
//
// Usage: gvflib_run <mode> <seed> <particles> <tolerance> <speed_lo> <speed_hi> <test.txt> <tmpl1.txt> [tmpl2.txt ...]
//   mode: "matched" (no acceleration, no rotation, settings as in pyGVF)
//         "own"     (GVFlib's own model: acceleration and rotation states on)
// Each .txt file holds one observation per line (whitespace-separated values).
// Output (stdout): one line per frame: frame, ms, likeliest template, then per template
// probability, speed and mean scale.
// Standard headers first, so that the #define below reaches only GVFlib's own classes.
#include <algorithm>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <memory>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <vector>
#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <string.h>
#define private protected          // reach the random generators without editing GVFlib
#include "GVF.h"
#undef private
using namespace std;

static vector<vector<float>> load(const string &path) {
    vector<vector<float>> rows; ifstream f(path); string line;
    while (getline(f, line)) {
        istringstream ss(line); vector<float> r; float v;
        while (ss >> v) r.push_back(v);
        if (!r.empty()) rows.push_back(r);
    }
    return rows;
}

class Runner : public GVF {
public:
    void configure(const string &mode, unsigned seed, int n, float tol, float lo, float hi) {
        normgen.seed(seed); unifgen.seed(seed + 7919);
        parameters.numberParticles = n;
        parameters.resamplingThreshold = n / 2;             // pyGVF: resample when ESS < N/2
        setTolerance(sqrt(2.0f) * tol);                     // GVFlib: exp(-d2/tol^2); pyGVF: exp(-d2/(2 tol^2))
        parameters.alignmentVariance = 0.001f;              // pyGVF alignment_sd
        parameters.dynamicsVariance = vector<float>(2, 0.01f);   // pyGVF dynamics_sd
        parameters.scalingsVariance = vector<float>(1, 0.01f);   // pyGVF scalings_sd
        parameters.alignmentSpreadingCenter = 0.0f;  parameters.alignmentSpreadingRange = 0.2f;  // |U(-0.1,0.1)| = U(0,0.1)
        parameters.dynamicsSpreadingCenter = 0.5f * (lo + hi); parameters.dynamicsSpreadingRange = hi - lo;
        parameters.scalingsSpreadingCenter = 1.05f;  parameters.scalingsSpreadingRange = 0.9f;  // U(0.6, 1.5)
        parameters.dimWeights = vector<float>(3, 1.0f);     // plain squared distance, as in pyGVF
        own = (mode == "own");
        if (own) {
            parameters.rotationsSpreadingCenter = 0.0f; parameters.rotationsSpreadingRange = 0.5f;  // GVFlib defaults
        } else {
            parameters.dynamicsVariance[1] = 0.0f;          // no acceleration noise
            parameters.rotationsSpreadingCenter = 0.0f; parameters.rotationsSpreadingRange = 0.0f;  // no rotation
        }
    }
    void retrain() { train(); }                           // re-allocate state with the new particle count
    void begin() {
        startGesture();                                     // GVFlib: restart() -> initPrior()
        if (!own) for (auto &d : dynamics) if (d.size() > 1) d[1] = 0.0f;   // no acceleration
    }
    bool own = false;
};

int main(int argc, char **argv) {
    if (argc < 9) { fprintf(stderr, "usage: see header\n"); return 2; }
    string mode = argv[1]; unsigned seed = stoul(argv[2]); int n = stoi(argv[3]);
    float tol = stof(argv[4]), lo = stof(argv[5]), hi = stof(argv[6]);
    vector<vector<float>> test = load(argv[7]);
    Runner g;
    g.setState(GVF::STATE_LEARNING);
    for (int a = 8; a < argc; a++) {
        g.startGesture();
        for (auto &obs : load(argv[a])) g.addObservation(obs);
    }
    g.setState(GVF::STATE_FOLLOWING);                       // adds the last template, trains
    g.configure(mode, seed, n, tol, lo, hi);
    g.retrain();
    g.begin();
    for (size_t t = 0; t < test.size(); t++) {
        auto t0 = chrono::steady_clock::now();
        GVFOutcomes &o = g.update(test[t]);
        double ms = chrono::duration<double, milli>(chrono::steady_clock::now() - t0).count();
        printf("%zu %.6f %d", t, ms, o.likeliestGesture);
        for (size_t k = 0; k < o.likelihoods.size(); k++) {
            float sc = 0; for (float s : o.scalings[k]) sc += s; sc /= o.scalings[k].size();
            printf(" %.6g %.6g %.6g", o.likelihoods[k], o.dynamics[k][0], sc);
        }
        printf("\n");
    }
    return 0;
}
