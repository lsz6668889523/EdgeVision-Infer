#include "edgevision/types.hpp"

#include <cassert>
#include <iostream>

int main() {
  edgevision::Detection det{{10.0f, 20.0f, 110.0f, 220.0f}, 0.92f, 0};
  assert(det.box.x2 > det.box.x1);
  assert(det.box.y2 > det.box.y1);
  assert(det.score > 0.5f);
  assert(det.class_id == 0);

  const std::string info = edgevision::build_info();
  assert(info.find("EdgeVision-Infer") != std::string::npos);

  std::cout << "[PASS] smoke_test (" << info << ")\n";
  return 0;
}
