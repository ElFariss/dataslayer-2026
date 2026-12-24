/* Auto-generated standalone C99 INT8 edge student: D_NanoDSTCN_c8_d1_p26_6fps_KD (NanoDSTCN-c8-d1) */
#pragma once
#include <stdint.h>
#include <math.h>

#define D_NanoDSTCN_c8_d1_p26_6fps_KD_IN_CH 26
#define D_NanoDSTCN_c8_d1_p26_6fps_KD_SEQ_LEN 6
#define D_NanoDSTCN_c8_d1_p26_6fps_KD_STAT_DIM 208
#define D_NanoDSTCN_c8_d1_p26_6fps_KD_NUM_CLASSES 9

static const float D_NanoDSTCN_c8_d1_p26_6fps_KD_SMU[26] = {
    9.6370235e-02f, 1.7665792e-01f, 2.2655059e-01f, -9.9141221e-04f, -2.0356197e-03f, 4.9666148e-03f, -2.1615356e-01f, 5.4370862e-01f,
    -3.5823103e-02f, 1.7337367e-03f, -3.8247178e-03f, -7.2656393e-02f, 1.5608070e+00f, 1.8640978e+00f, 1.8603163e+00f, 1.9697578e+00f,
    1.3730712e+00f, 1.1242763e+00f, 2.0742965e+00f, 1.6355343e+00f, 4.2953547e-03f, 7.6788436e-03f, 1.2937081e+00f, 1.1404682e+00f,
    9.8539072e-01f, -2.0780209e-01f
};

static const float D_NanoDSTCN_c8_d1_p26_6fps_KD_SINV[26] = {
    1.1871671e+01f, 1.0134612e+01f, 1.2910439e+01f, 3.6532627e+01f, 3.2826839e+01f, 5.9947712e+01f, 3.2026775e+00f, 2.9528503e+00f,
    6.1679559e+00f, 1.1459676e+02f, 5.9210323e+01f, 8.0610228e+00f, 7.4632955e-01f, 9.1204166e-01f, 8.6817348e-01f, 9.6074188e-01f,
    1.6134956e+00f, 2.3852870e+00f, 1.0948089e+00f, 1.5092803e+00f, 5.0026310e+01f, 2.6247587e+01f, 1.4200510e+00f, 2.3557560e+00f,
    8.3337688e+00f, 4.4262094e+00f
};

static const int8_t D_NanoDSTCN_c8_d1_p26_6fps_KD_STEM_W[208] = {
    35, 28, -14, -23, -27, -127, 12, 67, 3, -65, 30, 46, -64, -14, 1, -21, -12, 59, -6, -67, -1, -32, -12, 24,
    -36, 27, -82, 8, 42, 11, 18, 18, 30, 40, 1, -78, -13, 45, 59, -35, -27, -73, 127, 25, 29, -44, 108, 17,
    15, -50, -27, 15, -38, 41, 5, 28, 3, -127, 14, -39, 9, 19, 81, -47, 17, 49, 51, 19, -56, 14, 76, 14,
    -56, -69, -111, -20, 26, -13, -89, 127, -72, -4, -2, 58, -83, 45, 4, -2, -30, -16, 28, 13, 78, 84, -40, -90,
    100, 81, -27, -30, -73, -18, 20, -36, -17, 70, 12, 12, -17, -18, -78, -28, -7, 7, 8, -14, 15, 11, 40, 57,
    -127, -83, -56, -91, -9, 19, 38, 6, -72, 45, 44, -16, -26, 13, -45, 33, -127, -71, 31, 18, 63, 55, -56, -35,
    -25, -17, 7, 49, -16, -29, -47, -44, 0, -57, 8, -20, 85, 36, 68, -31, -13, -125, 67, 16, -1, -12, -29, 0,
    -102, -11, -51, -8, 34, -26, 13, -46, -30, 7, 111, -127, -42, 36, 26, 3, 63, 15, -31, -15, -69, -87, -64, 7,
    19, -123, 64, 95, 72, -5, -39, -19, -87, -101, 5, 19, 127, 34, -38, -7
};

static const float D_NanoDSTCN_c8_d1_p26_6fps_KD_STEM_S[8] = {
    5.7241702e-03f, 7.1160723e-03f, 4.5389459e-03f, 2.7736246e-03f, 6.3213953e-03f, 8.0140391e-03f, 3.4149408e-03f, 7.7461652e-03f
};

static const float D_NanoDSTCN_c8_d1_p26_6fps_KD_STEM_B[8] = {
    -1.1653481e-01f, -1.3605978e-01f, -1.0226291e-01f, -4.0732560e-01f, -3.1933275e-01f, -1.1632901e-01f, -3.4348723e-01f, -5.0629526e-01f
};

static const int8_t D_NanoDSTCN_c8_d1_p26_6fps_KD_B0_DW_W[24] = {
    44, 127, 96, -108, -127, 16, -11, -71, -127, 93, 94, 127, -48, -84, -127, 20, 53, 127, 80, 127, 38, -96, -127, -68
};

static const float D_NanoDSTCN_c8_d1_p26_6fps_KD_B0_DW_S[8] = {
    8.4104408e-03f, 7.4035134e-03f, 1.6459038e-02f, 3.9193206e-02f, 7.8520076e-03f, 7.1458588e-03f, 8.6549018e-03f, 5.4997546e-03f
};

static const float D_NanoDSTCN_c8_d1_p26_6fps_KD_B0_DW_B[8] = {
    -7.1765739e-01f, 7.3970097e-01f, 1.3930123e+00f, -4.2437348e-01f, 1.0855674e+00f, -1.0074197e+00f, -5.8700454e-01f, 2.9873100e-01f
};

static const int8_t D_NanoDSTCN_c8_d1_p26_6fps_KD_B0_PW_W[64] = {
    28, -42, -127, -117, -62, -41, 8, 0, -45, -127, 70, 47, 92, -27, 3, 13, 122, -82, -99, -127, -22, -52, 23, -65,
    -10, -28, 109, -2, -127, -24, -42, 24, -48, 42, 91, 10, -127, 3, -42, -50, 86, 87, -97, -127, -16, -77, 98, -51,
    -46, 52, -83, -32, 48, -15, 102, -127, -119, -20, 12, 13, 70, 127, 1, -75
};

static const float D_NanoDSTCN_c8_d1_p26_6fps_KD_B0_PW_S[8] = {
    5.8328873e-03f, 1.2104074e-02f, 6.4534233e-03f, 1.7479116e-02f, 8.7059168e-03f, 3.5828156e-03f, 1.5069383e-02f, 7.5401636e-03f
};

static const float D_NanoDSTCN_c8_d1_p26_6fps_KD_B0_PW_B[8] = {
    1.2716104e+00f, -1.3175430e+00f, 1.1206174e+00f, 2.9412961e-01f, -3.9037254e-01f, 7.8370266e-02f, 6.1527336e-01f, -3.5405728e-01f
};

static const int8_t D_NanoDSTCN_c8_d1_p26_6fps_KD_HEAD_W[144] = {
    25, -83, 11, 18, -52, 79, -34, -127, -1, 12, 24, 8, 4, 32, 27, -71, -3, -53, 4, -79, -127, 57, 27, 79,
    -30, -20, 6, -87, -76, 33, 36, 46, 25, -15, 0, -27, 127, -29, 45, 77, -11, 8, 7, -7, 101, -22, 44, 25,
    69, 47, 79, -44, -127, -63, 51, -43, 20, 22, 43, -49, -41, -47, 61, -37, -88, 127, -79, -10, -38, -53, -55, -6,
    -41, 62, -15, -14, -44, -31, -3, 1, -6, 58, 3, -10, -51, -127, -92, -14, 14, 60, 42, 28, 17, -35, 4, 11,
    -74, -27, -65, -86, -95, 14, -113, 127, -26, 14, 10, -65, -44, 60, -11, 117, -29, -14, -61, 127, 71, -52, -75, -88,
    -13, -5, -8, 54, 50, -19, -21, -35, 76, -68, 40, -58, -127, 20, -16, -98, 37, -12, 29, -53, -42, -5, 27, -63
};

static const float D_NanoDSTCN_c8_d1_p26_6fps_KD_HEAD_S[9] = {
    2.8617652e-03f, 4.1501927e-03f, 4.2034644e-03f, 2.8293745e-03f, 5.0919619e-03f, 3.0538212e-03f, 3.0303190e-03f, 4.3325387e-03f,
    3.5227535e-03f
};

static const float D_NanoDSTCN_c8_d1_p26_6fps_KD_HEAD_B[9] = {
    1.5817203e-01f, 1.2546119e-02f, -5.4050314e-01f, -2.9038414e-01f, 3.1009927e-01f, -1.3466488e-01f, -1.7368124e-01f, 1.7777056e-01f,
    8.2611018e-01f
};

static inline float D_NanoDSTCN_c8_d1_p26_6fps_KD_cheat_prob_from_logits(const float logits[9]) {
    float mx = logits[0];
    for (int i = 1; i < 9; ++i) if (logits[i] > mx) mx = logits[i];
    float ex[9], s = 0.0f;
    for (int i = 0; i < 9; ++i) { ex[i] = expf(logits[i] - mx); s += ex[i]; }
    return (ex[4] + ex[5] + ex[6] + ex[7]) / s;
}

static inline float D_NanoDSTCN_c8_d1_p26_6fps_KD_predict(const float *seq_tc, const float *stats) {
    (void)stats;
    float seq_n[156];
    for (int t = 0; t < 6; ++t) {
        for (int c = 0; c < 26; ++c) {
            float v = (seq_tc[t * 26 + c] - D_NanoDSTCN_c8_d1_p26_6fps_KD_SMU[c]) * D_NanoDSTCN_c8_d1_p26_6fps_KD_SINV[c];
            seq_n[t * 26 + c] = v < -6.0f ? -6.0f : (v > 6.0f ? 6.0f : v);
        }
    }
    float bufA[48], bufB[48], bufC[48];
    /* Stem 1x1 conv */
    for (int o = 0; o < 8; ++o) {
        const int8_t *row = &D_NanoDSTCN_c8_d1_p26_6fps_KD_STEM_W[o * 26];
        float sc = D_NanoDSTCN_c8_d1_p26_6fps_KD_STEM_S[o], bi_v = D_NanoDSTCN_c8_d1_p26_6fps_KD_STEM_B[o];
        for (int t = 0; t < 6; ++t) {
            const float *xt = &seq_n[t * 26];
            float acc = 0.0f;
            for (int c = 0; c < 26; ++c) acc += (float)row[c] * xt[c];
            float v = acc * sc + bi_v;
            bufA[o * 6 + t] = v > 0.0f ? v : 0.0f;
        }
    }
    /* Block 0 (dilation=1) */
    for (int c = 0; c < 8; ++c) {
        const int8_t *dw = &D_NanoDSTCN_c8_d1_p26_6fps_KD_B0_DW_W[c * 3];
        float sc = D_NanoDSTCN_c8_d1_p26_6fps_KD_B0_DW_S[c], bi_v = D_NanoDSTCN_c8_d1_p26_6fps_KD_B0_DW_B[c];
        for (int t = 0; t < 6; ++t) {
            float acc = 0.0f;
            int tm = t - 1, tp = t + 1;
            if (tm >= 0) acc += (float)dw[0] * bufA[c * 6 + tm];
            acc += (float)dw[1] * bufA[c * 6 + t];
            if (tp < 6) acc += (float)dw[2] * bufA[c * 6 + tp];
            float v = acc * sc + bi_v;
            bufB[c * 6 + t] = v > 0.0f ? v : 0.0f;
        }
    }
    for (int o = 0; o < 8; ++o) {
        const int8_t *pw = &D_NanoDSTCN_c8_d1_p26_6fps_KD_B0_PW_W[o * 8];
        float sc = D_NanoDSTCN_c8_d1_p26_6fps_KD_B0_PW_S[o], bi_v = D_NanoDSTCN_c8_d1_p26_6fps_KD_B0_PW_B[o];
        for (int t = 0; t < 6; ++t) {
            float acc = 0.0f;
            for (int c = 0; c < 8; ++c) acc += (float)pw[c] * bufB[c * 6 + t];
            float v = bufA[o * 6 + t] + acc * sc + bi_v;
            bufC[o * 6 + t] = v > 0.0f ? v : 0.0f;
        }
    }
    for (int i = 0; i < 48; ++i) bufA[i] = bufC[i];
    float feat[16];
    for (int c = 0; c < 8; ++c) {
        float sm = 0.0f, mx = bufA[c * 6];
        for (int t = 0; t < 6; ++t) {
            float v = bufA[c * 6 + t];
            sm += v;
            if (v > mx) mx = v;
        }
        feat[c] = sm * 0.1666667f;
        feat[8 + c] = mx;
    }
    float logits[9];
    for (int o = 0; o < 9; ++o) {
        const int8_t *row = &D_NanoDSTCN_c8_d1_p26_6fps_KD_HEAD_W[o * 16];
        float acc = 0.0f;
        for (int i = 0; i < 16; ++i) acc += (float)row[i] * feat[i];
        logits[o] = acc * D_NanoDSTCN_c8_d1_p26_6fps_KD_HEAD_S[o] + D_NanoDSTCN_c8_d1_p26_6fps_KD_HEAD_B[o];
    }
    return D_NanoDSTCN_c8_d1_p26_6fps_KD_cheat_prob_from_logits(logits);
}
