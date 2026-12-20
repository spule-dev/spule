// Copyright 2026 spule-dev
// SPDX-License-Identifier: Apache-2.0

#ifndef SPULE_DIST_LOCAL_COMM_HPP
#define SPULE_DIST_LOCAL_COMM_HPP

#include <memory>
#include <utility>

#include "dist/comm.hpp"

namespace spule::dist {

// Creates a coupled pair of in-process 2-rank communicators (rank 0, rank 1)
// sharing a thread-safe rendezvous hub on one node. Matches RdmaComm's exact
// wire semantics (FP32 or BF16 RNE) so full TP=2 engine parity can be verified
// locally on a single GPU before running across two nodes.
std::pair<std::unique_ptr<Comm>, std::unique_ptr<Comm>> make_local_two_rank_comms(
    bool wire_bf16 = true);

}  // namespace spule::dist

#endif  // SPULE_DIST_LOCAL_COMM_HPP
