#pragma once

#include <cstdint>
#include <string>

namespace edgevision {

struct BBox {
  float x1 = 0.0f;
  float y1 = 0.0f;
  float x2 = 0.0f;
  float y2 = 0.0f;
};

struct Detection {
  BBox box{};
  float score = 0.0f;
  int32_t class_id = -1;
};

struct InferConfig {
  int32_t input_width = 640;
  int32_t input_height = 640;
  float conf_threshold = 0.25f;
  float iou_threshold = 0.45f;
  int32_t num_threads = 4;
};

std::string build_info();

}  // namespace edgevision
