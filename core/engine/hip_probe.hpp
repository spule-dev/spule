// Copyright 2026 spule-dev
// SPDX-License-Identifier: Apache-2.0

#ifndef SPULE_ENGINE_HIP_PROBE_HPP
#define SPULE_ENGINE_HIP_PROBE_HPP

#include <cstdint>

#include "spule_api.h"

namespace spule::engine {

SpuleStatus hip_probe_device(SpuleDeviceInfo* out);
SpuleStatus hip_selftest(uint32_t* out_magic);

}  // namespace spule::engine

#endif  // SPULE_ENGINE_HIP_PROBE_HPP
