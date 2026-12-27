    typedef struct {
        const float* logits;
        int n_vocab;
        const int* history;
        int history_len;
        int top_k;
        float top_p;
        float min_p;
        float temperature;
        int min_keep;
        int penalty_last_n;
        float penalty_repeat;
        float penalty_freq;
        float penalty_present;
        unsigned long long seed;
        unsigned long long counter;
        int greedy;
        const float* logit_bias;
        int gumbel;
        int pmin;
        int plen;
        int* out;
    } strata_ace_sampler_greedy_args_t;

    static int strata_ace_sampler_hist_count(const int* h, int n, int v) {
        int c = 0;
        for (int i = 0; i < n; ++i) if (h[i] == v) ++c;
        return c;
    }

    static unsigned int strata_ace_sampler_umulhi(unsigned int a, unsigned int b) {
        unsigned long long p = (unsigned long long) a * (unsigned long long) b;
        return (unsigned int) (p >> 32);
    }

    /* Philox 4x32-10：与原生实现一致，流只依赖 (seed, counter)。 */
    static float strata_ace_sampler_philox_uniform(unsigned long long seed, unsigned long long counter) {
        unsigned int c0 = (unsigned int) counter;
        unsigned int c1 = (unsigned int) (counter >> 32);
        unsigned int c2 = (unsigned int) seed;
        unsigned int c3 = (unsigned int) (seed >> 32);
        for (int i = 0; i < 10; ++i) {
            const unsigned int hi0 = strata_ace_sampler_umulhi(0x9E3779B9u, c0);
            const unsigned int hi1 = strata_ace_sampler_umulhi(0xBB67AE85u, c2);
            const unsigned int lo0 = 0x9E3779B9u * c0;
            const unsigned int lo1 = 0xBB67AE85u * c2;
            const unsigned int n0 = hi1 ^ c1 ^ (unsigned int) i;
            const unsigned int n1 = lo1;
            const unsigned int n2 = hi0 ^ c3;
            const unsigned int n3 = lo0;
            c0 = n0; c1 = n1; c2 = n2; c3 = n3;
        }
        return (float) (c0 >> 8) * (1.0f / 16777216.0f);
    }

    static double strata_ace_sampler_gumbel_exp(unsigned long long seed, unsigned long long counter, unsigned int token) {
        unsigned long long z = seed ^ (counter * 0x9E3779B97F4A7C15ull) ^
                               ((unsigned long long) token * 0xD1B54A32D192ED03ull);
        z += 0x9E3779B97F4A7C15ull;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        z ^= z >> 31;
        const double u = ((double) (z >> 11) + 0.5) * (1.0 / 9007199254740992.0);
        return -(double) klog((float) u);
    }
