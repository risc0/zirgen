// Copyright 2024 RISC Zero, Inc.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#pragma once

#include <string>
#include <vector>

#include "zirgen/Dialect/Zll/IR/IR.h"

namespace zirgen::snark {

// THIS CODE IS FOR TESTING ONLY AND RUNS 'system'!!!
std::vector<uint64_t>
run_circom(mlir::func::FuncOp func, const std::vector<uint32_t>& iop, const std::string& tmp_path);

// The values of the `iop` input signals that run_circom gives the circuit for a given IOP, as
// decimal strings, one per signal.
std::vector<std::string> iop_signals(mlir::func::FuncOp func, const std::vector<uint32_t>& iop);

// As run_circom, but with the `iop` input signals given directly, so that a test can supply
// values that an honest prover would not.  Throws if the witness cannot be generated.
std::vector<uint64_t> run_circom_signals(mlir::func::FuncOp func,
                                         const std::vector<std::string>& signals,
                                         const std::string& tmp_path);

} // namespace zirgen::snark
