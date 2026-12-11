#include "edgevision/types.hpp"

#include <sstream>

namespace edgevision {

std::string build_info() {
  std::ostringstream oss;
  oss << "EdgeVision-Infer v0.1.0 | C++" << (__cplusplus / 100 % 100);
#ifdef EDGEVISION_ASAN_ENABLED
  oss << " | ASan+UBSan: ON";
#else
  oss << " | ASan+UBSan: OFF";
#endif
#ifdef EDGEVISION_AVX2_ENABLED
  oss << " | AVX2: ON";
#else
  oss << " | AVX2: OFF";
#endif
  return oss.str();
}

}  // namespace edgevision
