// Selector parity for sigmoid routers with a load-balancing bias (p = aff + lbias).
// MoEspresso has no such router, so the oracle is the independent Python selector in scripts/replay_check.py;
// scripts/cps_parity/bias_parity.py writes the cases, runs this program and compares.
// Build: clang++ -std=c++17 -O2 -I <llama.cpp>/src test_bias_parity.cpp -o test_bias_parity

#include "llama-cps-select.h"

#include <cstdio>
#include <cstring>
#include <vector>

int main(int argc, char ** argv) {
    if (argc < 3) {
        fprintf(stderr, "usage: %s cases.bin out.bin\n", argv[0]);
        return 2;
    }
    FILE * f = fopen(argv[1], "rb");
    FILE * g = fopen(argv[2], "wb");
    if (!f || !g) {
        perror("open");
        return 2;
    }
    char magic[4];
    uint32_t n_cases = 0;
    if (fread(magic, 1, 4, f) != 4 || memcmp(magic, "CPBP", 4) != 0 || fread(&n_cases, 4, 1, f) != 1) {
        fprintf(stderr, "bad header\n");
        return 2;
    }
    cps_select_scratch scratch;
    for (uint32_t c = 0; c < n_cases; ++c) {
        int32_t n_expert = 0, k = 0, protect = 0, allow = 0;
        float factor = 0;
        if (fread(&n_expert, 4, 1, f) != 1 || fread(&k, 4, 1, f) != 1 || fread(&protect, 4, 1, f) != 1 ||
            fread(&allow, 4, 1, f) != 1 || fread(&factor, 4, 1, f) != 1) {
            fprintf(stderr, "truncated at case %u\n", c);
            return 2;
        }
        std::vector<float>   p(n_expert), aff(n_expert), lbias(n_expert);
        std::vector<uint8_t> resident(n_expert);
        if (fread(p.data(), 4, n_expert, f) != (size_t) n_expert || fread(aff.data(), 4, n_expert, f) != (size_t) n_expert ||
            fread(lbias.data(), 4, n_expert, f) != (size_t) n_expert || fread(resident.data(), 1, n_expert, f) != (size_t) n_expert) {
            fprintf(stderr, "truncated at case %u\n", c);
            return 2;
        }
        cps_select_params prm;
        prm.factor  = factor;
        prm.protect = protect;
        std::vector<int32_t> out(k);
        const cps_select_result r = cps_select(p.data(), resident.data(), n_expert, k, allow != 0, prm, out.data(), nullptr,
                scratch, aff.data(), lbias.data());
        const int32_t biased = r.biased ? 1 : 0;
        fwrite(&biased, 4, 1, g);
        fwrite(&r.changed, 4, 1, g);
        fwrite(out.data(), 4, k, g);
    }
    fclose(f);
    fclose(g);
    return 0;
}
