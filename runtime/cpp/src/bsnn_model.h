// Thin BSNN wrapper: one input, N outputs, outside buffers, monotonic run+wait timing done by the caller.
#pragma once
#include <bsnn.h>

#include <cstdint>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>

struct OutputView {
  std::string name;      // ONNX tensor name, e.g. cls3
  const uint8_t* data;   // raw quantized bytes (DWH: channel fastest)
  int dtype;             // bsnn_tensor_dtype
  int channels, width, height;
  int channel_pitch;     // elements between two pixels
  std::vector<float> scale;  // per-channel dequant scale
};

class BsnnModel {
 public:
  explicit BsnnModel(const std::string& meta_path) {
    if (!check(bsnn_init(&ctx_, meta_path.c_str(), BSNN_FLAG_ENABLE_BUFFER_OUTSIDE, 0,
                         BSNN_CORE_MASK_AUTO), "bsnn_init")) return;
    int inputs = 0, outputs = 0;
    if (!check(bsnn_query(ctx_, BSNN_QUERY_MODEL_INPUTS_NUMS, &inputs, sizeof(inputs)), "query inputs") ||
        !check(bsnn_query(ctx_, BSNN_QUERY_MODEL_OUTPUTS_NUMS, &outputs, sizeof(outputs)), "query outputs") ||
        inputs != 1 || outputs < 1) {
      std::cerr << "unexpected tensor count: " << inputs << ", " << outputs << std::endl;
      return;
    }
    in_attr_.resize(1);
    out_attr_.resize(outputs);
    if (!check(bsnn_query(ctx_, BSNN_QUERY_MODEL_INPUTS_ATTR, in_attr_.data(), sizeof(bsnn_tensor_attr)), "input attr") ||
        !check(bsnn_query(ctx_, BSNN_QUERY_MODEL_OUTPUTS_ATTR, out_attr_.data(),
                          out_attr_.size() * sizeof(bsnn_tensor_attr)), "output attr")) return;
    size_t internal = 0;
    if (!check(bsnn_query(ctx_, BSNN_QUERY_MODEL_INTERNAL_SIZE, &internal, sizeof(internal)), "internal size")) return;
    if (internal > 0) {
      internal_mem_ = bsnn_mem_create(ctx_, internal);
      if (!internal_mem_ || !check(bsnn_set_internal_mem(ctx_, 0, internal_mem_), "set internal")) return;
    }
    in_mem_ = bsnn_mem_create(ctx_, in_attr_[0].size);
    if (!in_mem_ || !check(bsnn_set_input_mem(ctx_, 0, 0, in_mem_), "set input")) return;
    for (int i = 0; i < outputs; ++i) {
      BSNN_MEM m = bsnn_mem_create(ctx_, out_attr_[i].size);
      if (!m || !check(bsnn_set_output_mem(ctx_, i, 0, m), "set output")) return;
      out_mem_.push_back(m);
      const bsnn_tensor_attr& a = out_attr_[i];
      OutputView v;
      v.name = a.tensor_name ? a.tensor_name : "";
      v.data = static_cast<const uint8_t*>(m->va);
      v.dtype = a.dtype;
      v.channels = a.dims[0];
      v.width = a.dims[1];
      v.height = a.dims[2];
      v.channel_pitch = a.pitches[0];
      for (int c = 0; c < v.channels; ++c) {
        float s = 1.0f;
        if (a.quant && a.quant->quantized && a.quant->channel_count > 0)
          s = a.quant->quant_infos[a.quant->channel_count > c ? c : 0].scale;
        v.scale.push_back(s);
      }
      views_.push_back(v);
    }
    dataunit_ = bsnn_get_dataunit(ctx_);
    ok_ = dataunit_ != nullptr;
  }

  ~BsnnModel() {
    if (dataunit_) bsnn_put_dataunit(ctx_, dataunit_);
    for (auto m : out_mem_) bsnn_mem_destroy(ctx_, m);
    if (in_mem_) bsnn_mem_destroy(ctx_, in_mem_);
    if (internal_mem_) bsnn_mem_destroy(ctx_, internal_mem_);
    if (ctx_) bsnn_deinit(ctx_);
  }

  bool valid() const { return ok_; }
  size_t input_bytes() const { return in_attr_.empty() ? 0 : in_attr_[0].size; }
  float input_scale() const {
    const bsnn_tensor_attr& a = in_attr_[0];
    return (a.quant && a.quant->quantized && a.quant->channel_count > 0) ? a.quant->quant_infos[0].scale : 1.0f;
  }
  uint8_t* input() { return static_cast<uint8_t*>(in_mem_->va); }
  const std::vector<OutputView>& outputs() const { return views_; }

  // Sync input, run, wait, sync outputs.
  bool run() {
    if (!ok_) return false;
    if (!check(bsnn_mem_sync(ctx_, in_mem_, BSNN_MEM_SYNC_TO_DEVICE), "sync input")) return false;
    bsnn_infer infer{};
    infer.timeout_ms = 5000;
    infer.dataunit = dataunit_;
    if (!check(bsnn_run(ctx_, &infer), "bsnn_run") || !check(bsnn_wait(ctx_, &infer), "bsnn_wait")) return false;
    for (auto m : out_mem_)
      if (!check(bsnn_mem_sync(ctx_, m, BSNN_MEM_SYNC_FROM_DEVICE), "sync output")) return false;
    return true;
  }

 private:
  static bool check(BSNN_RET ret, const char* what) {
    if (ret != BSNN_SUCCESS) {
      std::cerr << what << " failed: " << ret << std::endl;
      return false;
    }
    return true;
  }
  BSNN_CTX ctx_ = nullptr;
  BSNN_DATAUNIT dataunit_ = nullptr;
  BSNN_MEM in_mem_ = nullptr, internal_mem_ = nullptr;
  std::vector<BSNN_MEM> out_mem_;
  std::vector<bsnn_tensor_attr> in_attr_, out_attr_;
  std::vector<OutputView> views_;
  bool ok_ = false;
};
