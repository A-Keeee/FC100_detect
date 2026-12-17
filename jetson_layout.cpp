// CPU window search. Link to the same OpenCV as Python cv2, independently of CUDA OpenCV.
#include <opencv2/imgproc.hpp>
#include <opencv2/imgproc/imgproc_c.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <exception>
#include <map>
#include <vector>

namespace py = pybind11;
namespace {
struct Candidate {
    cv::RotatedRect rect;
    std::vector<cv::Point> contour;
    double short_side, long_side, area, extent, white, contrast;
    int threshold;
    double quality() const { return white * extent * contrast; }

    py::tuple pack() const {
        py::array_t<double> center(2);
        center.mutable_data()[0] = rect.center.x;
        center.mutable_data()[1] = rect.center.y;
        py::array_t<float> box({4, 2});
        cv::Point2f points[4];
        rect.points(points);
        std::memcpy(box.mutable_data(), points, sizeof(points));
        py::array_t<int> path({int(contour.size()), 1, 2});
        std::memcpy(path.mutable_data(), contour.data(), contour.size() * sizeof(cv::Point));
        return py::make_tuple(center, box, path, short_side, long_side, area, extent, white, contrast, threshold);
    }
};

struct Scratch {
    cv::Mat mask, inner, ring;
    std::map<int, std::vector<int>> kernels;
    CvMemStorage* storage = cvCreateMemStorage();
    ~Scratch() { cvReleaseMemStorage(&storage); }
    // Dilate each horizontal foreground run with the exact OpenCV ellipse spans.
    // This avoids scanning the entire patch once for every nonzero kernel pixel.
    void dilate(int pad) {
        auto& radii = kernels[pad];
        if (radii.empty()) {
            auto ellipse = cv::getStructuringElement(cv::MORPH_ELLIPSE, {2 * pad + 1, 2 * pad + 1});
            for (int y = 0; y < ellipse.rows; ++y)
                radii.push_back(cv::countNonZero(ellipse.row(y)) / 2);
        }
        ring.create(inner.size(), CV_8U);
        ring.setTo(0);
        for (int y = 0; y < inner.rows; ++y) {
            const auto* row = inner.ptr(y);
            for (int x = 0; x < inner.cols;) {
                if (!row[x]) { ++x; continue; }
                const int start = x;
                while (x < inner.cols && row[x]) ++x;
                for (int r = std::max(0, y - pad); r <= std::min(inner.rows - 1, y + pad); ++r) {
                    const int dx = radii[r - y + pad];
                    const int lo = std::max(0, start - dx), hi = std::min(inner.cols, x + dx);
                    std::memset(ring.ptr(r) + lo, 255, hi - lo);
                }
            }
        }
    }
};

class Search {
    cv::Mat gray, saturation;
    double max_area;
    int threads;
    bool keep_alternates;
    std::vector<Candidate> found, alternates;
    std::vector<int> done;

    void scan(int threshold, std::vector<Candidate>& result) const {
        // cvFindContours uses the same scanner as cv2.findContours (OpenCV 4.5.4).
        // Keep the padded border and traversal order, skip allocating arrays for tiny contours.
        thread_local Scratch work;
        cvClearMemStorage(work.storage);
        work.mask.create(gray.rows + 2, gray.cols + 2, CV_8U);
        cv::Mat mask = work.mask(cv::Rect(1, 1, gray.cols, gray.rows));
        cv::inRange(gray, 0, threshold, mask);
        CvMat header = cvMat(work.mask);
        CvSeq* first = nullptr;
        cvFindContours(&header, work.storage, &first, sizeof(CvContour), CV_RETR_EXTERNAL,
                       CV_CHAIN_APPROX_SIMPLE, cvPoint(-1, -1));
        cv::AutoBuffer<double> buffer;
        for (CvSeq* seq = first; seq; seq = seq->h_next) {
            if (seq->total < 3) continue;
            const cv::Rect bounds = reinterpret_cast<CvContour*>(seq)->rect;
            if (bounds.x <= 0 || bounds.y <= 0 || bounds.br().x >= gray.cols ||
                bounds.br().y >= gray.rows || (bounds.width - 1) * (bounds.height - 1) < 16) continue;
            const cv::Mat contour = cv::cvarrToMat(seq, false, true, 0, &buffer);
            const double area = cv::contourArea(contour);
            if (area < 16 || area >= max_area) continue;
            const auto rect = cv::minAreaRect(contour);
            const double w = rect.size.width, h = rect.size.height;
            const double small = std::min(w, h), large = std::max(w, h);
            if (small < 3 || large / small > 2.3) continue;
            const double extent = area / (w * h);
            if (extent < .60) continue;
            const int pad = std::max(4, cvRound(small * .35));
            const auto roi = cv::Rect(bounds.x - pad, bounds.y - pad, bounds.width + 2 * pad,
                                      bounds.height + 2 * pad) & cv::Rect(0, 0, gray.cols, gray.rows);
            auto& inner = work.inner;
            inner.create(roi.size(), CV_8U);
            inner.setTo(0);
            const cv::Point* pts = contour.ptr<cv::Point>();
            int n = seq->total;
            cv::fillPoly(inner, &pts, &n, 1, 255, cv::LINE_8, 0, -roi.tl());
            const cv::Mat local = gray(roi);
            int64_t sum = 0;
            int count = 0;
            for (int y = 0; y < roi.height; ++y) {
                const auto* in = inner.ptr(y);
                const auto* g = local.ptr(y);
                for (int x = 0; x < roi.width; ++x) {
                    if (in[x]) { sum += g[x]; ++count; }
                }
            }
            if (!count) continue;
            const double mean = double(sum) / count;
            const int white_limit = int(std::max(100., mean + 30));
            work.dilate(pad);
            int white_count = 0;
            count = sum = 0;
            for (int y = 0; y < roi.height; ++y) {
                const auto* in = inner.ptr(y);
                const auto* ring = work.ring.ptr(y);
                const auto* g = local.ptr(y);
                const auto* sat = saturation.ptr(roi.y + y) + roi.x;
                for (int x = 0; x < roi.width; ++x) {
                    if (!ring[x] || in[x]) continue;
                    ++count;
                    sum += g[x];
                    white_count += g[x] > white_limit && sat[x] < 85;
                }
            }
            if (!count) continue;
            const double contrast = double(sum) / count - mean, white = double(white_count) / count;
            if (contrast < 30 || white < .40) continue;
            result.push_back({rect, {pts, pts + n}, small, large, area, extent, white, contrast, threshold});
        }
    }

    void merge(Candidate&& c) {
        for (auto& other : found) {
            const double dx = double(c.rect.center.x) - other.rect.center.x;
            const double dy = double(c.rect.center.y) - other.rect.center.y;
            if (std::sqrt(dx*dx + dy*dy) >= .55 * std::min(c.short_side, other.short_side)) continue;
            if (c.quality() > other.quality()) std::swap(c, other);
            if (keep_alternates) alternates.emplace_back(std::move(c));
            return;
        }
        found.emplace_back(std::move(c));
    }

public:
    Search(py::array_t<unsigned char> image, double fraction, int workers, bool keep)
        : threads(workers), keep_alternates(keep) {
        if (image.ndim() != 3 || image.shape(2) != 3 || !image.size() ||
            image.strides(2) != 1 || image.strides(1) != 3 || image.strides(0) < 3 * image.shape(1))
            throw std::invalid_argument("Expected packed BGR rows");
        py::gil_scoped_release release;
        cv::Mat src(image.shape(0), image.shape(1), CV_8UC3,
                    const_cast<unsigned char*>(image.data()), image.strides(0));
        max_area = fraction * src.rows * src.cols;
        cv::Mat hsv;
        cv::cvtColor(src, gray, cv::COLOR_BGR2GRAY);
        cv::cvtColor(src, hsv, cv::COLOR_BGR2HSV);
        cv::extractChannel(hsv, saturation, 1);
    }

    py::tuple extract(const std::vector<int>& thresholds) {
        if (thresholds.size() < done.size() || !std::equal(done.begin(), done.end(), thresholds.begin()))
            throw std::invalid_argument("Threshold retry must extend the original thresholds");
        {
            py::gil_scoped_release release;
            const int start = int(done.size()), n = int(thresholds.size()) - start;
            std::vector<std::vector<Candidate>> batches(n);
            std::vector<std::exception_ptr> errors(n);
            const int workers = std::clamp(threads, 1, std::max(1, n));
            // Finish expensive intermediate thresholds early. Merge only in reference order.
            #pragma omp parallel for num_threads(workers) schedule(dynamic, 1) if(workers > 1)
            for (int i = 0; i < n; ++i) {
                int k = (i + n / 2) % n;
                try { scan(thresholds[start+k], batches[k]); }
                catch (...) { errors[k] = std::current_exception(); }
            }
            for (const auto& err : errors) if (err) std::rethrow_exception(err);
            for (auto& batch : batches) for (auto& c : batch) merge(std::move(c));
            done = thresholds;
        }
        // Sorting found itself would change which duplicate wins in a later retry.
        std::vector<const Candidate*> order;
        for (const auto& c : found) order.push_back(&c);
        std::stable_sort(order.begin(), order.end(), [](auto a, auto b){ return a->area > b->area; });
        py::list output, extra;
        for (auto c : order) output.append(c->pack());
        for (const auto& c : alternates) extra.append(c.pack());
        return py::make_tuple(output, extra);
    }
};
} // namespace

PYBIND11_MODULE(_jetson_layout, m) {
    py::class_<Search>(m, "Search")
        .def(py::init<py::array_t<unsigned char>, double, int, bool>())
        .def("extract", &Search::extract);
}
