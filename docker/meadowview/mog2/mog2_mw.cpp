// Grayscale MOG2 background subtraction, used by frigate/motion/mog2_mw.py.
//
// Gives the same result as cv::BackgroundSubtractorMOG2 with its default parameters and
// shadow detection, in about half the time:
// - it is compiled for one channel, while OpenCV loops over any number of channels
// - weights, variances, and means have one plane per gaussian. Most pixels only need the
//   first one or two gaussians, so the others are not loaded into the cache
// - pixels that are masked are skipped, and shadows are returned as background
//
// The model of a pixel is a list of up to GAUSSIANS gaussians, sorted by weight.

#include <cfloat>
#include <cmath>
#include <cstdint>

namespace {

// the defaults of OpenCV
constexpr int GAUSSIANS = 5;
constexpr float BACKGROUND_RATIO = 0.9f;
constexpr float VAR_THRESHOLD_GEN = 9.0f;
constexpr float VAR_INIT = 15.0f;
constexpr float VAR_MIN = 4.0f;
constexpr float VAR_MAX = 75.0f;
constexpr float COMPLEXITY_REDUCTION = 0.05f;
constexpr float SHADOW_THRESHOLD = 0.5f;

// one gaussian of all pixels follows the other
struct Pixel {
    float *weights, *variances, *means;
    int count;

    float &weight(int i) const { return weights[static_cast<int64_t>(i) * count]; }
    float &variance(int i) const { return variances[static_cast<int64_t>(i) * count]; }
    float &mean(int i) const { return means[static_cast<int64_t>(i) * count]; }

    // move a gaussian with a new weight up to its place, returns its new index
    int sort(int i, float new_weight) const {
        for (; i > 0 && !(new_weight < weight(i - 1)); i--) {
            weight(i) = weight(i - 1);
            variance(i) = variance(i - 1);
            mean(i) = mean(i - 1);
        }
        return i;
    }
};

// a shadow is darker than the background, but not by too much
bool is_shadow(const Pixel &model, int used, float value, float var_threshold) {
    float total = 0;
    for (int i = 0; i < used; i++) {
        const float mean = model.mean(i);
        const float numerator = value * mean;
        const float denominator = mean * mean;
        if (denominator == 0)
            return false;
        if (numerator <= denominator && numerator >= SHADOW_THRESHOLD * denominator) {
            const float ratio = numerator / denominator;
            const float diff = ratio * mean - value;
            if (diff * diff < var_threshold * model.variance(i) * ratio * ratio)
                return true;
        }
        total += model.weight(i);
        if (total > BACKGROUND_RATIO)
            return false;
    }
    return false;
}

}  // namespace

extern "C" {

// Update the model with a frame and set foreground to 255 where it does not fit, else 0.
// The arrays of the model have GAUSSIANS planes with count values, used has one plane.
// Pixels that are 0 in visible are not foreground and do not change the model.
void mog2_mw_apply(const uint8_t *frame, const uint8_t *visible, uint8_t *foreground,
                   float *weights, float *variances, float *means, uint8_t *used,
                   int count, double learning_rate, float var_threshold) {
    const float rate = static_cast<float>(learning_rate);
    const float keep = 1.0f - rate;
    const float prune = static_cast<float>(-learning_rate * COMPLEXITY_REDUCTION);

    for (int p = 0; p < count; p++) {
        if (!visible[p]) {
            foreground[p] = 0;
            continue;
        }

        const Pixel model{weights + p, variances + p, means + p, count};
        const float value = frame[p];
        bool background = false;
        bool fits = false;
        float total = 0;
        int n = used[p];
        int i = 0;

        // find the first gaussian that fits and move it towards the new value
        while (i < n && !fits) {
            float weight = keep * model.weight(i) + prune;
            const float variance = model.variance(i);
            const float mean = model.mean(i);
            const float diff = mean - value;
            const float distance = diff * diff;
            int target = i;

            if (total < BACKGROUND_RATIO && distance < var_threshold * variance)
                background = true;

            if (distance < VAR_THRESHOLD_GEN * variance) {
                fits = true;
                weight += rate;
                const float k = rate / weight;
                float new_variance = variance + k * (distance - variance);
                new_variance = new_variance > VAR_MIN ? new_variance : VAR_MIN;
                new_variance = new_variance < VAR_MAX ? new_variance : VAR_MAX;
                target = model.sort(i, weight);
                model.variance(target) = new_variance;
                model.mean(target) = mean - k * diff;
            }
            if (weight < -prune) {
                weight = 0;
                n--;
            }
            model.weight(target) = weight;
            total += weight;
            i++;
        }

        // the others only lose weight
        for (; i < n; i++) {
            float weight = keep * model.weight(i) + prune;
            if (weight < -prune) {
                weight = 0;
                n--;
            }
            model.weight(i) = weight;
            total += weight;
        }

        const float scale = std::fabs(total) > FLT_EPSILON ? 1.0f / total : 0.0f;
        for (i = 0; i < n; i++)
            model.weight(i) *= scale;

        // add a new gaussian, or replace the one with the lowest weight
        if (!fits && rate > 0) {
            int last = n == GAUSSIANS ? GAUSSIANS - 1 : n++;
            const float weight = n == 1 ? 1.0f : rate;
            for (i = 0; i < n - 1; i++)
                model.weight(i) *= keep;
            last = model.sort(last, weight);
            model.weight(last) = weight;
            model.variance(last) = VAR_INIT;
            model.mean(last) = value;
        }

        used[p] = static_cast<uint8_t>(n);
        foreground[p] = background || is_shadow(model, n, value, var_threshold) ? 0 : 255;
    }
}

// Write the weighted mean of the background gaussians, 0 for pixels without a model.
void mog2_mw_background(uint8_t *background, const float *weights, const float *means,
                        const uint8_t *used, int count) {
    for (int p = 0; p < count; p++) {
        float mean = 0;
        float total = 0;
        for (int i = 0; i < used[p]; i++) {
            const int64_t index = static_cast<int64_t>(i) * count + p;
            mean += weights[index] * means[index];
            total += weights[index];
            if (total > BACKGROUND_RATIO)
                break;
        }
        const float scale = std::fabs(total) > FLT_EPSILON ? 1.0f / total : 0.0f;
        const long rounded = std::lrint(mean * scale);
        background[p] = static_cast<uint8_t>(rounded < 0 ? 0 : rounded > 255 ? 255 : rounded);
    }
}

}  // extern "C"
