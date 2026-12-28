# SWP1 bitstream and SWN1 model

For the second model see [SWN2 resolution grids](grid/FORMAT.md). Both profiles use this directory and rANS stack. The SWN1 tile tags, traversal, network layout and number of events below apply to the original profile.

A file contains an opaque prefix, a rectangular, pixel-interleaved unsigned 16-bit raster with **13 channels**, and an opaque suffix. The decoder recovers the original byte string. Raw arrays typically have empty envelopes. TIFF parsing happens only at input. See [supported input layouts](USAGE.md).

All byte fields and sample words are little-endian. Signed fields use two's complement. Coordinates, bit numbers, channels, groups and array offsets start at zero. Rectangles are in row-major order. Checksums use IEEE CRC-32 as in `zlib.crc32`, with `123456789` producing hexadecimal `cbf43926`. Use full model digests for distribution. A CRC is for accidental damage and makes no identity or authenticity guarantee.

* [Directory reader and writer](src/container.rs)
* [NumPy decoder](research/reference.py) · [scalar entropy specification](research/ans.py)
* [Independent event and tile reconstruction](tools/trace.py) · [test streams](tests/vectors)

## Directory and image bytes

Let `C = ceil(width/64)`, `R = ceil(height/64)`, `N = C R`. The image is tiled in units of at most 64 × 64, using the remaining width or height at the right or bottom boundary. Dimensions are positive. The native limit is 536,870,912 decoded bytes including both sides of the envelope. Check all lengths before allocation, using arithmetic wide enough to detect overflow.

| Offset | Bytes | Field |
| ---: | ---: | --- |
| 0 | 8 | `53 57 50 31 0d 0a 1a 0a` |
| 8 | 4 | SWN1 or SWN2 model CRC |
| 12 | 4 | Raster width |
| 16 | 4 | Raster height |
| 20 | 4 | Prefix length P |
| 24 | 4 | Suffix length S |
| 28 | 12N | One directory entry per tile, row by row |
| 28 + 12N | P | Verbatim source prefix |
| 28 + 12N + P | S | Verbatim source suffix |
| 28 + 12N + P + S | 4 | CRC of all preceding bytes |
| 32 + 12N + P + S | variable | Concatenated tile payloads |

Each entry has three u32 words, the **exclusive end** relative to the beginning of all payloads, CRC of this tile's entire encoded payload, and CRC of this tile's uncompressed pixel bytes. The first tile begins at relative byte zero. Every subsequent tile begins at the previous end. For an edge-adjusted tile width w and height h, require `5 ≤ length ≤ 1 + 26wh`. No padding or trailing bytes are allowed.

The output is prefix, then the original raster with tile rows scattered to the corresponding image coordinates, then suffix. The uncompressed tile checksum covers its own contiguous interleaved rectangle before scattering, excluding prefix, suffix and padding. A window reader checks the directory, model and all touched tiles. Unread payloads remain unverified. The [native window API](src/container.rs) returns only the requested raw samples.

## Tile grammar

`00` starts a literal tile and is followed by exactly `26wh` raw bytes. A coded tile has a first byte in `80..8f` hexadecimal and a total length at most `26wh`. All other tags are invalid.

| Bit | Meaning when set |
| ---: | --- |
| 0 | Visit horizontal odd coordinates in decreasing order |
| 1 | Visit vertical odd coordinates in decreasing order |
| 2 | A 64-bit column repetition mask follows |
| 3 | A 64-bit row repetition mask follows the column mask, if any |

A present mask must be nonzero. An absent mask is zero. Bit 0 and bits beyond the last coordinate must be clear. A set bit at coordinate p means that line repeats its immediate predecessor in every channel. Runs are allowed. Map an original coordinate to the compact plane by subtracting the population count up through bit p inclusive. The plane's length equals the original length minus the total population count. Expand only after finishing the compact tile. The remaining bytes hold exactly one rANS message.

The current [encoder](src/grid.rs) flags every exact adjacent repeat. It scores directions on the compact tile, independently for each axis. For every line in the six group-0 bands, visit odd p from 3 with `p + 3 < length`. Let L and R be neighbors at −1 and +1, LL and RR at −3 and +3. Set `a = 20 v[p] − 12 (L + R) + 2 (LL + RR)` and `b = 3 (L − R) − 2 (LL − RR)`. Reverse if the sum of `abs(a + b)` is strictly less than the sum of `abs(a − b)`. Send the decision. A decoder never needs those future samples. The encoder selects literal storage if the resulting coded tile exceeds the raw pixel byte count.

## SWN1 layout

The model is exactly 84,332 bytes. [The shipped file](models/eurosat-v1.swn) ends with `28 09 77 78`. Its SHA-256 is `27fa2b5668f2b5a97468d61f06da8227895ccc6e818fd6b819d74c84dc589759`. A matching model ID is required even if a file happens to contain only literal tiles.

| Offset | Bytes | Field |
| ---: | ---: | --- |
| 0 | 8 | `53 57 4e 31 0d 0a 1a 0a` |
| 8 | 1,280 | 64 × 10 signed i16 filter coefficients in Q14 |
| 1,288 | 9,120 | Four networks of 2,280 bytes each, in group order |
| 10,408 | 73,920 | 560 × 66 positive u16 symbol frequencies. Each row sums to 32,768 |
| 84,328 | 4 | CRC of bytes 0 through 84,327 inclusive |

All matrices are row-major. For each of the three layers, read a weight matrix of shape `outputs × inputs` as i8, then a vector of `outputs` i32 biases. Shapes in order are (32,48), (16,32), (2,16). Weights lie in [−127,127], biases in [−1,048,576,1,048,576].

The filter bank uses signed offsets `D = [−7,−5,−4,−3,−2,−1,1,3,5,7]`. For row `8u + v` the coefficient at d must vanish outside `−u ≤ d ≤ v`. Row zero sums to zero. Every other row sums to 16,384. See [model layout and range checks](research/layout.py).

## Causal traversal

Process one complete channel before starting the next. Band numbers here are zero-based storage indices. Index 12 is B8A in the EuroSAT file order. The within-list index i drives the network's final six one-hot features.

| Stage | Channels, in order | Prediction group |
| --- | --- | --- |
| Coarse grid and detail | 10, 11, 4, 5, 6, 12 | 0 for anchors, 3 for both detail passes |
| Smooth bands | 0, 8, 9 | 1 |
| Full-resolution bands | 3, 2, 1, 7 | 2 |

In group 0, visit even rows and even columns in raster order with step 2. Fill the rest of this channel using both passes below. Groups 1 and 2 visit the whole plane in raster order with step 1.

1. Horizontal detail uses the even rows in increasing row order. The **outer** loop is over odd x in the signaled direction. For each x, scan those rows in increasing order.
2. Vertical detail uses every column in increasing column order. The outer loop is over odd y in the signaled direction. For each y, scan the columns in increasing order.

The preceding line in a detail pass is absent at the first line of each new position. Each earlier spectral plane is already complete. Its ordered reference list is determined by the current band.

```text
band   references       band   references
   0   4, 11               7   12, 2
   1   2, 3                8   12, 6
   2   3, 4                9   none
   3   4, 11              10   none
   4   11, 10             11   10
   5   10, 4              12   6, 5
   6   5, 10
```

## Exact feature construction

All divisions `//` below round toward negative infinity. `trunc` alone divides toward zero. `%` has a nonnegative result for positive divisors. Use at least signed 64-bit intermediates for filter sums, scaled location shifts and entropy renormalization bounds. Booleans become 0 or 1. The following helpers are shared by all four networks.

```text
sat(v)     = clamp(v, −127, 127)
L(v)       = floor(log2(max(1, abs(v))))   via highest set bit
N(v,e)     = sat((48 v + (2^e // 2)) // 2^e)
B(v)       = sat(12 L(v) − 120 + (12 v // 2^L(v)))
onehot(i)  = six entries with 96 at index i and zero elsewhere
```

### Raster features, groups 0, 1 and 2

For step d, use eight samples `[W,N,NW,NE,WW,NN,NWW,NNW]` west, north, northwest, northeast, two west, two north, one north and two west, two north and one west. Each displacement unit is d. Clip two-step negative coordinates at zero. If the east coordinate would be outside the plane, NE uses N.

* At the origin return center A = 0, exponent e = 11 and two eight-vectors of zeros.
* On the remaining top row set every neighbor to W except WW. On the remaining left column set every neighbor to N except NE and NN.
* Elsewhere use the eight samples directly. At all non-origin locations let A be the median of W, N and W + N − NW. Let e be L of the largest absolute neighbor difference from A. The normalized vector U contains `N(neighbor − A,e)` for each sample in order.

In the formulas below N with parentheses is the normalization function. Set `base8 = 8 A`. Begin the feature vector with U followed by

```text
N(W + N − 2 A, e)
N(W + N − NW − A, e)
N(abs(W−WW) + abs(NW−NWW) + abs(NE−N), e+1)
N(abs(N−NN) + abs(NW−NNW) + abs(W−NW), e+1)
```

For each spectral reference, repeat the neighbor calculation at the same location and stride to obtain its center J, exponent f, raw vector V and normalized vector Q. Let z be its known value at this pixel. Set `r = N(z−J,f)`, `m = dot(U,Q)`, `p = 512 + dot(Q,Q)`. Append the following twelve entries per reference.

```text
r, N(z−V[0],f), N(z−V[1],f), Q[0], Q[1], Q[2], Q[3],
B(z), sat(12 (f−6)), sat(trunc(32 m / p)), sat(trunc(r m / p)), sat(12 (e−f))
```

Zero-pad to length 36. Append `sat(12 (e−6)), B(A), 96 [x=0], 96 [y=0], 64 [x<2d], 64 [y<2d]`, then `onehot(i)`.

### Detail features, group 3

Let p be the current odd position on a line, n its length. Start with u and v equal to `min(p,7)` and `min(n−1−p,7)`. Swap u and v for a reverse scan. In the ten-tap list D, use `p + d` in a forward scan, `p − d` in a reverse scan. A tap exists only for `−u ≤ d ≤ v`. This includes earlier detail positions at d = −2 and −4.

Apply filter row `8u + v` to the current line, summing available products, then set `base8 = clamp((sum + 1024) // 2048, 0, 524280)`. This estimator returns eighths of a sample. Set `C = (base8 + 4) // 8`. Form ten errors from tap values minus C, using zero error for unavailable taps. Let s be L of the greatest absolute error. Discount s by 0, 2, 4 or 7 when `min(u,v)` is respectively 0, 1–2, 3–4 or 5–7. Set e to this discounted value clipped below at zero.

Begin with the ten errors normalized by `N(error,s)`, then `24 (base8 − 8 C)` and `sat(12 (s−6))`. Add one block for the preceding line in this band and up to two blocks for the corresponding line in earlier reference bands. For an absent block append six zeros. For each present block, apply the same filter to that line, giving prediction t in eighths. With z its sample at p, compute

```text
r = 8 z − t
a = sat(12 (L(r) − 4))
b = 24 (((t+4) % 8) − 4)
preceding line   N(r,e+3), sat(8 abs(r)), N(z−C,s), b, 96, a
reference band   N(r,e+3), sat(8 abs(r)), a, b, B(z), 96
```

At length 30, append

```text
24 (u−3), 24 (v−3), 96 [vertical], 96 [reverse], sat(12 (e−5)), B(C),
96 [u<1], 96 [u<3], 96 [u<5], 96 [v<1], 96 [v<3], 96 [v<5], onehot(i)
```

### Prediction and probability row

Apply the group's three affine transforms. For the first and second layer, transform each affine result a using `clamp((a + 2^(s−1)) // 2^s, 0, 127)`, with shift s = 8 and then 7. The last layer returns signed location h and log-scale g without activation.

```text
mu8    = clamp(base8 + (h 2^e + 128) // 256, 0, 524280)
level  = clamp(4 e + (g + 256) // 512, −16, 63)
center = (mu8 + 4) // 8
k      = max(level // 4 − 2, 0)
frac   = mu8 − 8 center
if k > 0, replace frac with (frac + 4 + 2^(k−1)) // 2^k
sign   = −1 if frac < 0, otherwise 1
row    = 140 group + 5 (level − 4 k + 16) + abs(frac)
```

For unsigned sample y, let `step = 2^k`. Divide `y − center + step // 2` by step to obtain floor quotient q and remainder low. If `abs(q) ≤ 32`, encode symbol `32 + sign q` and k low bits. Otherwise encode symbol 65 and the full 16-bit unsigned y. Every row has 66 positive masses and total 32,768. No CDF updates occur within or between tiles.

## One byte-normalized rANS stack

Set `T = 32768`, `L = 2^23`, `H = 256 L`. Within the current row, a symbol has start A equal to the sum of earlier frequencies and mass F equal to its own frequency. The payload starts with a four-byte state X followed by normalization bytes in read order. Require `L ≤ X < H`. To refill, while X is below L, consume one byte b and set `X = 256 X + b`. Running out of bytes is an error.

For each retained event in traversal order, use its prediction row and do the following.

1. Find the unique symbol with `A ≤ X % T < A + F`. Update `X = (X // T) F + (X % T) − A` and refill.
2. Let m be 16 for symbol 65 or k otherwise. Set `bits = X % 2^m`, `X = X // 2^m` and refill.
3. For symbol 65, return bits, rejecting an unnecessary escape when the resulting sample would have fit an ordinary symbol. Otherwise recover `center + sign (symbol − 32) 2^k + bits − (2^k // 2)` and require an unsigned 16-bit result.

After exactly `13 × compact_width × compact_height` events, require X = L and all bytes consumed. For encoding, start at X = L and traverse events **backwards**. Emitting a byte appends `X % 256` to a temporary stack and replaces X with `X // 256`.

```text
while X 2^m ≥ H        emit one byte
X = X 2^m + bits
while X T ≥ H F        emit one byte
X = (X // F) T + A + (X % F)
```

Write the final X in little-endian order followed by the temporary stack in reverse. Each tile starts its own stack. The implementation uses no binary floating-point probability calculation.

## Walk through the first event

[`row.swp`](tests/vectors/row.swp) has 228 bytes. Its image is 23 × 1, with no prefix or suffix. The 28-byte header, one 12-byte entry and the directory CRC place tag `80` at byte 44. Bytes 45 through 48 are `82 05 f3 18`, giving state 418,579,842.

The first channel is 10 at (0,0), with group 0, index 0, base8 = 0 and e = 11. The first 36 features are zero. The remaining twelve are `60, −120, 96, 96, 64, 64, 96, 0, 0, 0, 0, 0`. The embedded model returns h = 1,678 and g = −1,937. This gives mu8 = 13,424, level 40, center 1,678, k = 8 and row 120.

The slot 1,410 lies in [1,063, 1,613) for symbol 25. The first state update gives 7,026,047. Refill with `fc`, read eight low bits (252), then refill with `f8`. The resulting state is 1,798,668,280. The decoded value is `1678 − 7 × 256 + 252 − 128 = 10`. It belongs at byte offset 20 of the raw output.

## Checking another implementation

```sh
python -m research.reference tests/vectors/row.swp row.raw
python -m tools.trace
python tools/build_lab.py --check --extract shipped.wasm
node tools/check-wasm.mjs shipped.wasm
```

The [eight synthetic streams](tests/vectors) cover all four scan directions, single-axis images, literal storage and uneven edge tiles. The [four SWN1 example streams](web/samples) include actual TIFF metadata. Two additional SWN2 samples have a [separate trace](grid/tools/trace.py). For each tile, the last two programs compare [trace digests](tests/vectors/trace.json) with a NumPy reconstruction. Each 12-byte trace record in original tile row, pixel and channel order contains i32 mu8, i8 level, u8 group, u16 observed frequency, u8 number of literal bits, a zero byte and u16 event rank. Repeated sites have twelve zero bytes. Literal tiles show predictions from the bypassed coding path. Trace records are diagnostic and occupy no space in SWP1.
