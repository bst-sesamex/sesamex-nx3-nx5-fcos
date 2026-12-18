// FCOS-ResNet50 single-image demo.
// Usage: fcos_resnet50_det -m <path/to/fcos-resnet50-det.meta> -i <image> [-o out.jpg] [-l loops]
// Timing: steady_clock; inference = run+wait (incl. cache sync), median over loops after 3 warm-up runs.
#include <algorithm>
#include <iostream>
#include <string>
#include <vector>

#include "fcos_processor.h"
#include "timing.h"

int main(int argc, char** argv) {
  std::string image_path = "../../test_data/000000000139.jpg";
  std::string model_path = "../../model/c1200/fcos-resnet50-det-c1200/fcos-resnet50-det.meta";
  std::string output_path = "fcos-resnet50-det_inferresult.jpg";
  int loops = 10;
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "-m" && i + 1 < argc) model_path = argv[++i];
    else if (a == "-i" && i + 1 < argc) image_path = argv[++i];
    else if (a == "-o" && i + 1 < argc) output_path = argv[++i];
    else if (a == "-l" && i + 1 < argc) loops = std::max(1, std::stoi(argv[++i]));
  }
  cv::Mat image = cv::imread(image_path);
  if (image.empty()) {
    std::cerr << "cannot read image: " << image_path << std::endl;
    return 2;
  }
  BsnnModel model(model_path);
  if (!model.valid()) {
    std::cerr << "model initialization failed: " << model_path << std::endl;
    return 4;
  }
  FcosProcessor proc(model.input_scale());
  Timing t;
  t.start();
  proc.prepare(image, model.input());
  const double pre = t.elapsed_ms();
  for (int i = 0; i < 3; ++i)
    if (!model.run()) return 5;
  std::vector<double> inf;
  for (int i = 0; i < loops; ++i) {
    t.start();
    if (!model.run()) return 5;
    inf.push_back(t.elapsed_ms());
  }
  std::sort(inf.begin(), inf.end());
  const double med = inf[inf.size() / 2];
  t.start();
  const auto dets = proc.decode(model.outputs(), image.size());
  const double post = t.elapsed_ms();
  proc.draw(image, dets);
  int shown = 0;
  for (const auto& d : dets)
    if (d.score >= FcosProcessor::kDrawThr) {
      ++shown;
      std::printf(" - class %d %.2f at [%d, %d, %d, %d]\n", d.class_id, d.score, int(d.x1), int(d.y1), int(d.x2),
                  int(d.y2));
    }
  cv::imwrite(output_path, image);
  std::printf("-> detections: %zu (score >= %.1f: %d)\n", dets.size(), FcosProcessor::kDrawThr, shown);
  std::printf("-> preprocess time : %.3f ms\n", pre);
  std::printf("-> bsnn model inference time : %.3f ms (median of %d)\n", med, loops);
  std::printf("-> inference FPS: %.2f\n", 1000.0 / med);
  std::printf("-> post process time : %.3f ms\n", post);
  std::printf("-> saved: %s\n", output_path.c_str());
  return 0;
}
