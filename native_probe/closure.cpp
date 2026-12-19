#include <cstdint>
#include <limits>

using Value = long long;
static_assert(sizeof(Value) == 8);
constexpr Value infinity = std::numeric_limits<Value>::max();

// Inputs have a common exact denominator. Python checks 2*n*max_abs < infinity.
// A negative diagonal terminates the current matrix before the next pivot.
extern "C" int close_matrix(Value* matrix, int n) {
    for (int k = 0; k < n; ++k) {
        if (matrix[k*n+k] < 0) return 1;
        const Value* pivot = matrix + k*n;
        for (int i = 0; i < n; ++i) {
            Value* row = matrix + i*n;
            const Value left = row[k];
            if (left == infinity || i == k) continue;
            for (int j = 0; j < n; ++j) {
                if (pivot[j] == infinity) continue;
                const Value candidate = left + pivot[j];
                if (candidate < row[j]) row[j] = candidate;
            }
            if (row[i] < 0) return 1;
        }
    }
    return 0;
}
