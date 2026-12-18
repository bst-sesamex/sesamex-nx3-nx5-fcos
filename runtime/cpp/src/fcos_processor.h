// FCOS-ResNet50 pre/post-processing. Same algorithm as runtime/python/pybsnn_demo.py.
#pragma once
#include <opencv2/opencv.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <string>
#include <vector>
#if defined(__ARM_NEON) || defined(__aarch64__)
#include <arm_neon.h>
#endif

#include "bsnn_model.h"

struct Detection {
  float x1, y1, x2, y2, score;
  int class_id;  // COCO category_id (torchvision 91-class indexing)
};

class FcosProcessor {
 public:
  static constexpr int kSize = 640;
  static constexpr int kClasses = 91;
  static constexpr int kTopK = 1000;      // per level
  static constexpr int kMaxDet = 100;
  static constexpr float kScoreThr = 0.05f;
  static constexpr float kNmsThr = 0.6f;
  static constexpr float kDrawThr = 0.5f;

  explicit FcosProcessor(float input_scale) {
    const double mean[3] = {0.485, 0.456, 0.406}, std_[3] = {0.229, 0.224, 0.225};
    for (int c = 0; c < 3; ++c)
      for (int v = 0; v < 256; ++v) {
        double q = std::floor(((v / 255.0 - mean[c]) / std_[c]) / input_scale + 0.5);
        lut_[c][v] = static_cast<int8_t>(std::clamp(q, -128.0, 127.0));
      }
  }

  // Keep-ratio resize, top-left placement, zero (= mean colour) padding, planar RGB int8 (WHD).
  void prepare(const cv::Mat& bgr, uint8_t* dst) {
    ratio_ = std::min(float(kSize) / bgr.rows, float(kSize) / bgr.cols);
    const int w = std::lround(bgr.cols * ratio_), h = std::lround(bgr.rows * ratio_);
    cv::Mat resized;
    cv::resize(bgr, resized, cv::Size(w, h), 0, 0, cv::INTER_LINEAR);
    const size_t plane = size_t(kSize) * kSize;
    std::memset(dst, 0, plane * 3);
    int8_t* out0 = reinterpret_cast<int8_t*>(dst);
    int8_t* out1 = out0 + plane;
    int8_t* out2 = out0 + 2 * plane;
    for (int y = 0; y < h; ++y) {
      const uint8_t* row = resized.ptr<uint8_t>(y);
      const size_t row_off = size_t(y) * kSize;
      int8_t* d0 = out0 + row_off;
      int8_t* d1 = out1 + row_off;
      int8_t* d2 = out2 + row_off;
      int x = 0;
#if defined(__ARM_NEON) || defined(__aarch64__)
      for (; x + 16 <= w; x += 16) {
        uint8x16x3_t v = vld3q_u8(row + 3 * x);
        uint8_t b_buf[16], g_buf[16], r_buf[16];
        vst1q_u8(b_buf, v.val[0]);
        vst1q_u8(g_buf, v.val[1]);
        vst1q_u8(r_buf, v.val[2]);
        for (int k = 0; k < 16; ++k) {
          d0[x + k] = lut_[0][r_buf[k]];
          d1[x + k] = lut_[1][g_buf[k]];
          d2[x + k] = lut_[2][b_buf[k]];
        }
      }
#endif
      for (; x < w; ++x) {
        const uint8_t* p = row + 3 * x;
        d0[x] = lut_[0][p[2]];
        d1[x] = lut_[1][p[1]];
        d2[x] = lut_[2][p[0]];
      }
    }
  }

  std::vector<Detection> decode(const std::vector<OutputView>& outs, const cv::Size& original) const {
    struct Cand { float score; int cls; float box[4]; };
    std::vector<Cand> all;
    static const int strides[5] = {8, 16, 32, 64, 128};
    for (int lvl = 0; lvl < 5; ++lvl) {
      const OutputView* cls = find(outs, "cls" + std::to_string(lvl + 3));
      const OutputView* reg = find(outs, "reg" + std::to_string(lvl + 3));
      const OutputView* ctr = find(outs, "ctr" + std::to_string(lvl + 3));
      if (!cls || !reg || !ctr) continue;
      const int s = strides[lvl], W = cls->width, H = cls->height;
      std::vector<std::pair<float, int>> cand;  // (score, pixel*kClasses + class)
      const float thr2 = kScoreThr * kScoreThr;
      float max_cls_scale = 0.0f;
      if (cls->dtype == BSNN_TENSOR_INT8) {
        for (int c = 0; c < kClasses; ++c) max_cls_scale = std::max(max_cls_scale, cls->scale[c]);
      }
      const int8_t* cls_i8 = reinterpret_cast<const int8_t*>(cls->data);
      for (int p = 0; p < W * H; ++p) {
        const float sc = sigmoid(value(*ctr, p, 0));
        if (sc <= thr2) continue;
        // sqrt(sig(cls)*sig(ctr)) > thr  <=>  sig(cls) > thr^2 / sig(ctr)
        const float need = thr2 / sc;
        const float logit_min = need >= 1.0f ? 1e30f : std::log(need / (1.0f - need));
        if (cls->dtype == BSNN_TENSOR_INT8) {
          const int8_t* pc = cls_i8 + size_t(p) * cls->channel_pitch;
#if defined(__ARM_NEON) || defined(__aarch64__)
          if (max_cls_scale > 0.0f) {
            int8x16_t mx = vld1q_s8(pc);
            mx = vmaxq_s8(mx, vld1q_s8(pc + 16));
            mx = vmaxq_s8(mx, vld1q_s8(pc + 32));
            mx = vmaxq_s8(mx, vld1q_s8(pc + 48));
            mx = vmaxq_s8(mx, vld1q_s8(pc + 64));
            int8_t best_i8 = vmaxvq_s8(mx);
            for (int c = 80; c < kClasses; ++c) best_i8 = std::max(best_i8, pc[c]);
            if (static_cast<float>(best_i8) * max_cls_scale <= logit_min) continue;
          }
          const float32x4_t v_lmin = vdupq_n_f32(logit_min);
          int c = 0;
          for (; c + 8 <= kClasses; c += 8) {
            int16x8_t v16 = vmovl_s8(vld1_s8(pc + c));
            float32x4_t f0 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(v16))), vld1q_f32(&cls->scale[c]));
            float32x4_t f1 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(v16))), vld1q_f32(&cls->scale[c + 4]));
            uint32x4_t m0 = vcgtq_f32(f0, v_lmin);
            uint32x4_t m1 = vcgtq_f32(f1, v_lmin);
            if (vmaxvq_u32(vorrq_u32(m0, m1)) == 0) continue;
            for (int k = 0; k < 8; ++k) {
              const float l = pc[c + k] * cls->scale[c + k];
              if (l > logit_min) cand.push_back({std::sqrt(sigmoid(l) * sc), p * kClasses + c + k});
            }
          }
          for (; c < kClasses; ++c) {
            const float l = pc[c] * cls->scale[c];
            if (l > logit_min) cand.push_back({std::sqrt(sigmoid(l) * sc), p * kClasses + c});
          }
          continue;
#endif
        }
        for (int c = 0; c < kClasses; ++c) {
          const float l = value(*cls, p, c);
          if (l <= logit_min) continue;
          cand.push_back({std::sqrt(sigmoid(l) * sc), p * kClasses + c});
        }
      }
      const size_t k = std::min<size_t>(kTopK, cand.size());
      std::partial_sort(cand.begin(), cand.begin() + k, cand.end(),
                        [](const auto& a, const auto& b) { return a.first > b.first; });
      for (size_t i = 0; i < k; ++i) {
        const int p = cand[i].second / kClasses, c = cand[i].second % kClasses;
        const float cx = float((p % W) * s), cy = float((p / W) * s);  // torchvision: centre = index * stride
        Cand d{cand[i].first, c, {cx - value(*reg, p, 0) * s, cy - value(*reg, p, 1) * s,
                                  cx + value(*reg, p, 2) * s, cy + value(*reg, p, 3) * s}};
        for (float& v : d.box) v = std::clamp(v, 0.0f, float(kSize));
        all.push_back(d);
      }
    }
    std::stable_sort(all.begin(), all.end(), [](const Cand& a, const Cand& b) { return a.score > b.score; });
    std::vector<char> removed(all.size(), 0);
    std::vector<Detection> result;
    for (size_t i = 0; i < all.size() && int(result.size()) < kMaxDet; ++i) {
      if (removed[i]) continue;
      const Cand& a = all[i];
      for (size_t j = i + 1; j < all.size(); ++j)
        if (!removed[j] && all[j].cls == a.cls && iou(a.box, all[j].box) > kNmsThr) removed[j] = 1;
      Detection d{a.box[0] / ratio_, a.box[1] / ratio_, a.box[2] / ratio_, a.box[3] / ratio_, a.score, a.cls};
      d.x1 = std::clamp(d.x1, 0.0f, float(original.width));
      d.x2 = std::clamp(d.x2, 0.0f, float(original.width));
      d.y1 = std::clamp(d.y1, 0.0f, float(original.height));
      d.y2 = std::clamp(d.y2, 0.0f, float(original.height));
      result.push_back(d);
    }
    return result;
  }

  void draw(cv::Mat& image, const std::vector<Detection>& dets) const {
    for (const auto& d : dets) {
      if (d.score < kDrawThr) continue;
      cv::rectangle(image, {int(d.x1), int(d.y1)}, {int(d.x2), int(d.y2)}, cv::Scalar(37, 97, 151), 2);
      std::string label = std::to_string(d.class_id) + ":" + std::to_string(d.score).substr(0, 4);
      cv::putText(image, label, {int(d.x1), std::max(15, int(d.y1) - 3)}, cv::FONT_HERSHEY_SIMPLEX, 0.5,
                  cv::Scalar(37, 97, 151), 1);
    }
  }

 private:
  static float sigmoid(float v) { return 1.0f / (1.0f + std::exp(-v)); }
  static const OutputView* find(const std::vector<OutputView>& outs, const std::string& name) {
    for (const auto& o : outs)
      if (o.name == name) return &o;
    return nullptr;
  }
  // Dequantized value of channel c at pixel p (DWH layout: channel fastest, padded to channel_pitch).
  static float value(const OutputView& o, int p, int c) {
    const size_t i = size_t(p) * o.channel_pitch + c;
    switch (o.dtype) {
      case BSNN_TENSOR_INT8: return reinterpret_cast<const int8_t*>(o.data)[i] * o.scale[c];
      case BSNN_TENSOR_UINT8: return o.data[i] * o.scale[c];
      case BSNN_TENSOR_INT16: return reinterpret_cast<const int16_t*>(o.data)[i] * o.scale[c];
      case BSNN_TENSOR_UINT16: return reinterpret_cast<const uint16_t*>(o.data)[i] * o.scale[c];
      default: return reinterpret_cast<const float*>(o.data)[i];
    }
  }
  static float iou(const float* a, const float* b) {
    const float w = std::max(0.0f, std::min(a[2], b[2]) - std::max(a[0], b[0]));
    const float h = std::max(0.0f, std::min(a[3], b[3]) - std::max(a[1], b[1]));
    const float inter = w * h;
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter);
  }
  int8_t lut_[3][256];
  float ratio_ = 1.0f;
};
