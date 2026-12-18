// Per-frame stage benchmark: preprocess, inference (run + wait), postprocess (decode).
// One image per frame, single thread. Image decoding is not timed.
// Usage: fcos_resnet50_bench -m <.meta> --list <image list> [-w 10]
#include <algorithm>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#include "fcos_processor.h"
#include "timing.h"

static double median(std::vector<double> v) {
  std::sort(v.begin(), v.end());
  const size_t n = v.size();
  return n % 2 ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

int main(int argc, char** argv) {
  std::string model_path, list_path;
  int warmup = 10;
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "-m" && i + 1 < argc) model_path = argv[++i];
    else if (a == "--list" && i + 1 < argc) list_path = argv[++i];
    else if (a == "-w" && i + 1 < argc) warmup = std::stoi(argv[++i]);
  }
  if (model_path.empty() || list_path.empty()) {
    std::cerr << "usage: fcos_resnet50_bench -m <.meta> --list <image list> [-w 10]" << std::endl;
    return 1;
  }
  std::vector<std::string> images;
  std::ifstream in(list_path);
  for (std::string line; std::getline(in, line);)
    if (!line.empty()) images.push_back(line);
  BsnnModel model(model_path);
  if (!model.valid()) return 4;
  FcosProcessor proc(model.input_scale());
  Timing t;
  std::vector<double> pre, inf, post, total;
  for (size_t i = 0; i < images.size(); ++i) {
    cv::Mat image = cv::imread(images[i]);
    if (image.empty()) {
      std::cerr << "cannot read " << images[i] << std::endl;
      return 2;
    }
    t.start();
    proc.prepare(image, model.input());
    const double a = t.elapsed_ms();
    t.start();
    if (!model.run()) return 5;
    const double b = t.elapsed_ms();
    t.start();
    const auto dets = proc.decode(model.outputs(), image.size());
    const double c = t.elapsed_ms();
    if (int(i) < warmup) continue;
    pre.push_back(a);
    inf.push_back(b);
    post.push_back(c);
    total.push_back(a + b + c);
  }
  std::cout << "frames: " << inf.size() << std::endl;
  std::cout << "preprocess_median_ms: " << median(pre) << std::endl;
  std::cout << "inference_median_ms: " << median(inf) << std::endl;
  std::cout << "inference_fps: " << 1000.0 / median(inf) << std::endl;
  std::cout << "postprocess_median_ms: " << median(post) << std::endl;
  std::cout << "total_median_ms: " << median(total) << std::endl;
  return 0;
}
