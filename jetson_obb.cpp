// Single-class YOLO11-OBB backend. Only NumPy arrays cross the OpenCV ABI boundary.
#include <NvInferRuntime.h>
#include <opencv2/core/cuda_stream_accessor.hpp>
#include <opencv2/cudaarithm.hpp>
#include <opencv2/cudawarping.hpp>
#include <opencv2/imgproc.hpp>
#include <pybind11/numpy.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <iostream>
#include <memory>
#include <stdexcept>

namespace py = pybind11;
namespace trt = nvinfer1;
namespace gpu = cv::cuda;
using Clock = std::chrono::steady_clock;

namespace {
constexpr int side = 960;
constexpr int candidates = 18900;  // 120² + 60² + 30²

class Logger final : public trt::ILogger {
public:
    void log(Severity severity, const char* msg) noexcept override {
        if (severity <= Severity::kWARNING) std::cerr << "[TensorRT] " << msg << '\n';
    }
} logger;

std::string select_device(int index) {
    if (index < 0 || index >= gpu::getCudaEnabledDeviceCount())
        throw std::runtime_error("OpenCV CUDA 设备不可用：" + std::to_string(index));
    gpu::setDevice(index);
    gpu::DeviceInfo info(index);
    return "sm" + std::to_string(info.majorVersion()) + std::to_string(info.minorVersion());
}

std::string trt_version() {
    return std::to_string(getInferLibMajorVersion()) + "." + std::to_string(getInferLibMinorVersion())
        + "." + std::to_string(getInferLibPatchVersion()) + "." + std::to_string(getInferLibBuildVersion());
}

struct Letterbox {
    double gain;
    int width, height, left, top;

    explicit Letterbox(const cv::Mat& src)
        : gain(double(side) / std::max(src.cols, src.rows)),
          width(std::max(1, cvRound(src.cols * gain))),
          height(std::max(1, cvRound(src.rows * gain))),
          left((side - width) / 2), top((side - height) / 2) {}
};

py::object decode(const cv::Mat& out, const Letterbox& box, float threshold) {
    // Single class, max_det=1. The highest scoring box always survives rotated NMS.
    const float* scores = out.ptr<float>(4);
    int best = -1;
    for (int i = 0; i < candidates; ++i) {
        if (scores[i] > threshold && std::isfinite(scores[i])) {
            best = i;
            threshold = scores[i];
        }
    }
    if (best < 0) return py::none();
    const double x = (out.at<float>(0, best) - box.left) / box.gain;
    const double y = (out.at<float>(1, best) - box.top) / box.gain;
    double w = out.at<float>(2, best) / box.gain;
    double h = out.at<float>(3, best) / box.gain;
    double a = out.at<float>(5, best);
    if (!(w > 0 && h > 0) || !std::isfinite(x + y + w + h + a)) return py::none();
    if (w <= h) {
        std::swap(w, h);
        a += CV_PI / 2;
    }
    a -= std::floor(a / CV_PI) * CV_PI;
    const cv::Point2d center{x, y};
    const cv::Point2d u{w * std::cos(a) / 2, w * std::sin(a) / 2};
    const cv::Point2d v{-h * std::sin(a) / 2, h * std::cos(a) / 2};
    const cv::Point2d points[] = {center + u + v, center + u - v, center - u - v, center - u + v};
    py::array_t<float> xy({4, 2});
    auto coords = xy.mutable_unchecked<2>();
    for (int i = 0; i < 4; ++i) {
        coords(i, 0) = points[i].x;
        coords(i, 1) = points[i].y;
    }
    return py::make_tuple(xy, scores[best]);
}

class RoofLocator {
    gpu::Stream stream;
    gpu::Event before, after;
    gpu::GpuMat original, scaled, padded, normalized, input, output;
    cv::Mat host;
    std::unique_ptr<trt::IRuntime> runtime;
    std::unique_ptr<trt::ICudaEngine> engine;
    std::unique_ptr<trt::IExecutionContext> context;
    float confidence;

    bool valid(const char* name, trt::TensorIOMode mode, std::initializer_list<int> shape) const {
        auto dims = engine->getTensorShape(name);
        return engine->getTensorIOMode(name) == mode
            && dims.nbDims == int(shape.size()) && std::equal(shape.begin(), shape.end(), dims.d)
            && engine->getTensorDataType(name) == trt::DataType::kFLOAT
            && engine->getTensorFormat(name) == trt::TensorFormat::kLINEAR;
    }

    void preprocess(const cv::Mat& src, const Letterbox& box) {
        original.upload(src, stream);
        const bool resize = src.cols != box.width || src.rows != box.height;
        if (resize) {
            gpu::resize(original, scaled, {box.width, box.height}, 0, 0, cv::INTER_LINEAR, stream);
            ++cuda_resizes;
        }
        gpu::copyMakeBorder(resize ? scaled : original, padded,
                            box.top, side - box.height - box.top, box.left, side - box.width - box.left,
                            cv::BORDER_CONSTANT, cv::Scalar::all(114), stream);
        padded.convertTo(normalized, CV_32F, 1.0 / 255, 0, stream);
        // Split BGR directly into the RGB planes of the contiguous TensorRT buffer.
        gpu::GpuMat bgr[] = {input.rowRange(2 * side, 3 * side), input.rowRange(side, 2 * side),
                             input.rowRange(0, side)};
        gpu::split(normalized, bgr, stream);
    }

public:
    int cuda_resizes = 0;
    py::dict last_speed;

    RoofLocator(const std::string& plan, float confidence) : confidence(confidence) {
        runtime.reset(trt::createInferRuntime(logger));
        if (!runtime) throw std::runtime_error("TensorRT 初始化失败");
        engine.reset(runtime->deserializeCudaEngine(plan.data(), plan.size()));
        if (!engine) throw std::runtime_error("TensorRT 引擎加载失败，请在本机重新构建");
        if (engine->getNbIOTensors() != 2 ||
            !valid("images", trt::TensorIOMode::kINPUT, {1, 3, side, side}) ||
            !valid("output0", trt::TensorIOMode::kOUTPUT, {1, 6, candidates}))
            throw std::runtime_error("需要单类 OBB FP32 输入 [1,3,960,960] 和输出 [1,6,18900]");
        gpu::createContinuous(3 * side, side, CV_32F, input);
        gpu::createContinuous(6, candidates, CV_32F, output);
        context.reset(engine->createExecutionContext());
        if (!context || !context->setTensorAddress("images", input.data) ||
                        !context->setTensorAddress("output0", output.data))
            throw std::runtime_error("TensorRT 上下文或张量绑定失败");
    }

    py::object predict(py::array_t<unsigned char, py::array::c_style> image) {
        if (image.ndim() != 3 || image.shape(2) != 3 || image.size() == 0)
            throw std::invalid_argument("需要非空 H×W×3 BGR 图像");
        cv::Mat src(image.shape(0), image.shape(1), CV_8UC3, const_cast<unsigned char*>(image.data()));
        const auto start = Clock::now();
        Letterbox box(src);
        {
            py::gil_scoped_release release;
            preprocess(src, box);
            before.record(stream);
            if (!context->enqueueV3(gpu::StreamAccessor::getStream(stream)))
                throw std::runtime_error("TensorRT 推理失败");
            after.record(stream);
            output.download(host, stream);
            stream.waitForCompletion();
        }
        const auto ready = Clock::now();
        auto result = decode(host, box, confidence);
        const float inference = gpu::Event::elapsedTime(before, after);
        using Ms = std::chrono::duration<double, std::milli>;
        last_speed["preprocess"] = std::max(0., Ms(ready - start).count() - inference);
        last_speed["inference"] = inference;
        last_speed["postprocess"] = Ms(Clock::now() - ready).count();
        return result;
    }
};
}  // namespace

PYBIND11_MODULE(_jetson_obb, m) {
    m.def("select_device", &select_device);
    m.attr("trt_version") = trt_version();
    py::class_<RoofLocator>(m, "RoofLocator")
        .def(py::init<const std::string&, float>())
        .def("__call__", &RoofLocator::predict)
        .def_readonly("last_speed", &RoofLocator::last_speed)
        .def_readonly("cuda_resizes", &RoofLocator::cuda_resizes)
        .def_property_readonly("opencv_version", [](const RoofLocator&) { return CV_VERSION; })
        .def_property_readonly("tensorrt_version", [](const RoofLocator&) { return trt_version(); });
}
