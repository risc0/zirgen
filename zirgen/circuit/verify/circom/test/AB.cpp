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

#include "zirgen/circuit/verify/circom/test/AB.h"
#include "zirgen/compiler/zkp/poseidon_254.h"

#include <gtest/gtest.h>

namespace zirgen::snark {

TEST(SNARK, p254) {
  P254 x = 1234567;
  P254 pow20 = 1;
  for (size_t i = 0; i < 20; i++) {
    pow20 = pow20 * x;
  }
  assert(pow20 ==
         P254("9704507806522716394566620077678775344142006794597453436923221800576174385187"));
  assert(P254(pow20.toDigest()) == pow20);
}

TEST(SNARK, Poseidon) {
  std::vector<uint32_t> data = {0, 1, 2, 3, 4};
  assert(hexDigest(poseidon254Hash(data.data(), data.size())) ==
         "23c9befcaae5da458ef5bc090536a9203116e2dd8809e56ee38cdf246b5b0513");
}

TEST(SNARK, ArithAB) {
  std::vector<uint32_t> iop;
  push_fp(iop, 1024);
  push_fp(iop, 12356);
  doAB(1, iop, [&](Buffer out, ReadIopVal iop) {
    Val a = iop.readBaseVals(1)[0];
    Val b = iop.readBaseVals(1)[0];
    Val c = 17 * a + b;
    for (size_t i = 0; i < 20; i++) {
      c = c * a + b - inv(c * c + b);
      c = c & (17 * b);
    }
    out[0] = 17 * c - 23 * b;
  });
}

TEST(SNARK, Hash) {
  std::vector<uint32_t> iop;
  for (size_t i = 1; i <= 5; i++) {
    push_fp(iop, i);
  }
  doAB(5, iop, [&](Buffer out, ReadIopVal iop) {
    auto vals = iop.readBaseVals(5);
    auto digest1 = hash(vals);
    auto digest2 = fold(digest1, digest1);
    auto digest3 = fold(digest1, digest2);
    iop.commit(digest3);
    out[0] = iop.rngBits(7);
    out[1] = iop.rngBaseVal();
    for (size_t i = 0; i < 23; i++) {
      vals.push_back(iop.rngBaseVal());
    }
    iop.commit(hash(vals));
    out[2] = iop.rngBaseVal();
    Val a = iop.rngBaseVal();
    Val b = iop.rngBaseVal();
    Val c = iop.rngBaseVal();
    Val d = iop.rngBaseVal();
    out[3] = select(iop.rngBits(2), {a, b, c, d});
    iop.commit(select(a & 1, {hash({b}), hash({c})}));
    out[4] = iop.rngBaseVal();
  });
}

TEST(SNARK, HashEncode) {
  std::vector<uint32_t> huh = {5};
  std::vector<uint32_t> iop;
  push_fp(iop, 5);
  Digest d = poseidon254Hash(huh.data(), 1);
  push_digest(iop, d);
  doAB(1, iop, [&](Buffer out, ReadIopVal iop) {
    Val in = iop.readBaseVals(1)[0];
    DigestVal digest1 = iop.readDigests(1)[0];
    DigestVal digest2 = hash({in});
    assert_eq(digest1, digest2);
    auto digest3 = fold(digest1, digest2);
    iop.commit(digest3);
    out[0] = in + iop.rngBaseVal();
  });
}

// A field element read from the proof must be canonical, i.e. less than P.  hash packs 8
// elements into each input of the permutation in base P, so the readings (0, P - 1) and
// (P * (P - 1 - x), x) have the same digest for any x, and so give the same transcript.  If
// both were accepted, a prover could commit to the first and later open the second.
TEST(SNARK, NonCanonicalRead) {
  const uint64_t P = kBabyBearP;
  const uint64_t x = 5;
  std::vector<uint32_t> iop;
  push_fp(iop, 0);
  push_fp(iop, P - 1);
  auto func = [&](Buffer out, ReadIopVal iop) {
    auto vals = iop.readBaseVals(2);
    iop.commit(hash(vals));
    out[0] = vals[1];
    out[1] = iop.rngBaseVal();
  };
  // The colliding reading described above.
  doReject(
      2,
      iop,
      [&](std::vector<std::string>& signals) {
        signals[0] = std::to_string(P * (P - 1 - x));
        signals[1] = std::to_string(x);
      },
      func);
  // The smallest value that is out of range.
  doReject(
      2, iop, [&](std::vector<std::string>& signals) { signals[0] = std::to_string(P); }, func);
}

} // namespace zirgen::snark
