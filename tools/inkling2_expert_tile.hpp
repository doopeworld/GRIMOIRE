// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#include <cstddef>

namespace ink {

// NVFP4 payload and scales have separate arrays. In each, a 16-row by
// 128-value tile stores one dword per output row before the next dword.
// Payload tiles use 16 dwords per row, scale tiles use two.
constexpr std::size_t expert_tile_offset(int row, int k, int width, int words_per_row) {
    return (std::size_t(row / 16) * (width / 128) + k / 128) * (16 * words_per_row);
}

constexpr std::size_t expert_tile_word_offset(int row, int word, int width, int words_per_tile_row) {
    const int k = (word / words_per_tile_row) * 128;
    return expert_tile_offset(row, k, width, words_per_tile_row) + (word % words_per_tile_row) * 16 + row % 16;
}

} // namespace ink
