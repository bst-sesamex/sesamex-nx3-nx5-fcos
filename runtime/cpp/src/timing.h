#pragma once
#include <chrono>

class Timing {
 public:
  void start();
  double elapsed_ms() const;

 private:
  std::chrono::steady_clock::time_point start_time_{};
};
