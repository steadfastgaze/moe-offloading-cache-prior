// Selector parity: llama.cpp cache-prior study selector vs MoEspresso's cpu_oracle.
// Input: test vectors written from MoEspresso's CPU reference selector (cpu_oracle).
// Build: clang++ -std=c++17 -O2 -I <llama.cpp>/src test_selector_parity.cpp -o test_selector_parity

#include "llama-cps-select.h"

#include <cstdio>
#include <cstring>
#include <vector>

int main(int argc, char ** argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: %s cpu_oracle_vectors.bin\n", argv[0]);
        return 2;
    }
    FILE * f = fopen(argv[1], "rb");
    if (!f) {
        perror(argv[1]);
        return 2;
    }
    char magic[4];
    uint32_t n_cases = 0, n_expert = 0, k = 0;
    if (fread(magic, 1, 4, f) != 4 || memcmp(magic, "CPOV", 4) != 0 ||
        fread(&n_cases, 4, 1, f) != 1 || fread(&n_expert, 4, 1, f) != 1 || fread(&k, 4, 1, f) != 1) {
        fprintf(stderr, "bad header\n");
        return 2;
    }

    std::vector<float>    p(n_expert);
    std::vector<uint8_t>  resident(n_expert);
    std::vector<uint32_t> expected(k);
    std::vector<int32_t>  got(k);
    cps_select_scratch scratch;

    uint32_t n_ok = 0, n_biased = 0, n_changed_cases = 0, n_mismatch = 0, n_changed_mismatch = 0;
    for (uint32_t c = 0; c < n_cases; ++c) {
        float factor = 0;
        uint8_t mode[4];
        uint32_t changed = 0;
        if (fread(&factor, 4, 1, f) != 1 || fread(mode, 1, 4, f) != 4 ||
            fread(p.data(), 4, n_expert, f) != n_expert || fread(resident.data(), 1, n_expert, f) != n_expert ||
            fread(expected.data(), 4, k, f) != k || fread(&changed, 4, 1, f) != 1) {
            fprintf(stderr, "truncated at case %u\n", c);
            return 2;
        }
        cps_select_params prm;
        prm.factor  = factor;
        prm.protect = 2;
        const cps_select_result r = cps_select(p.data(), resident.data(), (int) n_expert, (int) k, mode[0] == 1, prm,
                got.data(), nullptr, scratch);
        n_biased += r.biased;
        n_changed_cases += changed > 0;
        bool same = true;
        for (uint32_t j = 0; j < k; ++j) {
            same = same && (uint32_t) got[j] == expected[j];
        }
        if (!same) {
            if (n_mismatch < 5) {
                fprintf(stderr, "case %u (factor %g mode %u): expected", c, factor, mode[0]);
                for (uint32_t j = 0; j < k; ++j) fprintf(stderr, " %u", expected[j]);
                fprintf(stderr, " got");
                for (uint32_t j = 0; j < k; ++j) fprintf(stderr, " %d", got[j]);
                fprintf(stderr, "\n");
            }
            ++n_mismatch;
        } else if ((uint32_t) r.changed != changed) {
            ++n_changed_mismatch;
        } else {
            ++n_ok;
        }
    }
    fclose(f);
    printf("{\"cases\": %u, \"identical\": %u, \"selection_mismatch\": %u, \"changed_count_mismatch\": %u, "
           "\"biased_cases\": %u, \"cases_with_changed_routes\": %u}\n",
           n_cases, n_ok, n_mismatch, n_changed_mismatch, n_biased, n_changed_cases);
    return (n_mismatch == 0 && n_changed_mismatch == 0) ? 0 : 1;
}
