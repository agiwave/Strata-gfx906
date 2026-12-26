// The rope scaling kind and the host/device qualifier of the rope-scaling maths (shared by rope_scaling.hpp and rope_yarn_math.hpp).
#pragma once

#define STRATA_ROPE_SCALING_HD    

namespace strata::kernels {

enum class RopeScalingType { None, Linear, YaRN };

}  // namespace strata::kernels
