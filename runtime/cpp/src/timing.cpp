#include "timing.h"

void Timing::start() {
  start_time_ = std::chrono::steady_clock::now();
}

double Timing::elapsed_ms() const {
  const auto elapsed = std::chrono::steady_clock::now() - start_time_;
  return std::chrono::duration<double, std::milli>(elapsed).count();
}
