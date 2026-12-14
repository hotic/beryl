#pragma once

// Exact KMP prefix matcher for single-token and multi-token </think> closing boundaries.
#include <cstdint>

namespace beryl::cuda {

struct ThinkBoundaryParams {
    float think_temperature = -1.0f;
    int32_t think_close_id = -1;
    int32_t think_close_seq[4] = {-1, -1, -1, -1};
    int32_t think_close_seq_n = 0;
};

inline int advance_seq_prefix(const int32_t* seq, int n, int matched, int32_t tok) {
    if (seq == nullptr || n <= 0) return 0;
    if (matched < 0 || matched >= n) matched = 0;
    if (tok == seq[matched]) return matched + 1;
    for (int k = matched; k > 0; --k) {
        if (seq[k - 1] != tok) continue;
        bool ok = true;
        for (int i = 0; i < k - 1; ++i) {
            if (seq[i] != seq[matched - (k - 1) + i]) {
                ok = false;
                break;
            }
        }
        if (ok) return k;
    }
    return 0;
}

inline bool advance_think_close(ThinkBoundaryParams& sp, int& seq_matched, int32_t tok) {
    if (sp.think_close_id < 0 && sp.think_close_seq_n <= 0) return false;
    bool hit = (sp.think_close_id >= 0 && tok == sp.think_close_id);
    if (!hit && sp.think_close_seq_n > 0) {
        const int n = sp.think_close_seq_n <= 4 ? sp.think_close_seq_n : 4;
        seq_matched = advance_seq_prefix(sp.think_close_seq, n, seq_matched, tok);
        if (seq_matched == n) hit = true;
    }
    if (hit) {
        sp.think_close_id = -1;
        sp.think_close_seq_n = 0;
        sp.think_temperature = -1.0f;
        seq_matched = 0;
        return true;
    }
    return false;
}

inline int find_think_close_cut(const ThinkBoundaryParams& sp, int seq_matched, const int32_t* out, int from, int to) {
    if ((sp.think_close_id < 0 && sp.think_close_seq_n <= 0) || out == nullptr || from > to) return -1;
    ThinkBoundaryParams tmp = sp;
    int m = seq_matched;
    for (int i = from; i <= to; ++i) {
        if (advance_think_close(tmp, m, out[i])) return i;
    }
    return -1;
}

}  // namespace beryl::cuda
