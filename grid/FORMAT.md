# SWN2 resolution grids in SWP1

Grid is a second model and tile grammar for [SWP1](../FORMAT.md#directory-and-image-bytes). Its directory, envelopes, bounds, byte order, CRC-32 and 64 × 64 tile partition are unchanged. The model ID at offset 8 selects the grammar for the **whole archive**, including literal tiles. The [dual reader](src/profiles.rs) dispatches to the installed model with that ID. The automatic encoder compares two complete archives and breaks ties in favor of SWN1. It never mixes profiles within a file.

This specification uses zero-based indices, exclusive upper bounds, arithmetic right shifts and floor division `//`, including for negative operands. Use wide signed intermediates for dots, sums, scaling and state products. The sample range after the common right shift is still stored and predicted in unsigned words. Real-valued log probabilities appear only in diagnostics.

* [Rust tile traversal](src/tile.rs) · [Causal context](src/context.rs) · [Model checks](src/model.rs)
* [Independent Python reader](research/reader.py) · [Geometry](research/lifting.py) · [Scalar rANS](../research/ans.py)
* [Trace a word through the coder](#one-red-sample) · [Rebuild and verify](REPRODUCE.md)

## Model

[The distributed SWN2](models/cloudsen12-v2.swn) is exactly **94,224 bytes**, SHA-256 `1bd4057b0dd36f247110f70a216c0147b8c5ed27187e8d51dcbaf6c36909fe20`. The last four bytes are `05 33 06 6d`, giving ID `6d063305`. A CRC checks accidental corruption. Compare the full digest when exchanging models.

| Offset | Bytes | Contents |
| ---: | ---: | --- |
| 0 | 8 | `53 57 4e 32 0d 0a 1a 0a` |
| 8 | 4 | u32 spectral flag, 0 or 1. The distributed model has 1 |
| 12 | 20,288 | Four networks in expert order, 5,072 bytes each |
| 20,300 | 73,920 | 560 rows of 66 positive u16 frequencies per row, each row summing to 32,768 |
| 94,220 | 4 | CRC of the preceding 94,220 bytes |

All multibyte values are little-endian. For each network read three layers. For each layer read a row-major i8 matrix with shape `(outputs, inputs)` followed by an i32 vector of `outputs` biases. The shapes in order are `(48,64)`, `(32,48)` and `(4,32)`. Accept weights in [−127,127] and biases in [−1048576,1048576]. Reject any other model extent, flag, value outside these bounds or checksum mismatch.

## Tile syntax

For the tile's true width w and height h, the single byte `00` followed by exactly `26wh` bytes denotes literal interleaved pixels. A coded tile is at most `26wh` bytes including its header. The encoder chooses literal storage if coding would exceed that bound.

1. Read one byte in hexadecimal `90..9f`. Its low nibble s gives the common right shift in bits. Read a flag byte. Bits 6 and 7 must be zero.
2. For each family **in order**, read an optional u64 column mask if bit `2f` is set, then an optional u64 row mask if bit `2f+1` is set. Omitted masks are zero. Present masks must be nonzero. In both cases bit zero and bits outside the dimension must be clear.
3. **Before the next family**, if the spectral flag is 1, read the slopes for this family in the traversal order below. Each listed guide contributes a signed i8 in [−127,127]. The model with flag 0 omits all slopes and uses zero-valued guides. Unused positions of each triple always take zero.
4. After all three families comes one [rANS stack](../FORMAT.md#one-byte-normalized-rans-stack) for the tile, starting with a little-endian u32 state.

Family masks and expert numbers serve different purposes. A family shares rectangle boundaries between bands. An expert shares a neural network and a block of 140 probability rows. Band numbers are storage indices, so index 12 is B8A.

| Family f | Band | Guide indices in slope order | Expert |
| ---: | ---: | --- | ---: |
| 0 | 2 | — | 0 |
| 0 | 1 | 2 | 1 |
| 0 | 3 | 2, 1 | 1 |
| 0 | 7 | 2, 3, 1 | 2 |
| 1 | 4 | 3, 7, 2 | 2 |
| 1 | 5 | 4, 7, 3 | 2 |
| 1 | 6 | 5, 7, 4 | 2 |
| 1 | 12 | 6, 7, 5 | 2 |
| 1 | 10 | 12, 4, 7 | 3 |
| 1 | 11 | 10, 12, 4 | 3 |
| 2 | 0 | 1, 2, 3 | 3 |
| 2 | 8 | 12, 0, 7 | 3 |
| 2 | 9 | 8, 0, 10 | 3 |

With spectral prediction there are 33 slopes. The header thus takes 35 bytes plus eight per present mask. The shift is the minimum count of trailing zero bits across all original tile words, capped at 15. An all-zero tile uses 15. The encoder works on the words right-shifted by s until the final output step.

## Geometry and spectral information

Bit j in an axis mask is set **if and only if** that complete column or row duplicates its immediate predecessor in every band of the family. For each axis, enumerate clear bits in increasing order within the dimension. Each is the start of an interval ending at the next start or at the image edge of this tile. The product of two intervals is one footprint. Only its top left value is coded. All values in it must match exactly in each band. Neither resolution labels nor a fixed stride are needed.

Process the 13 bands in the order in the table. For each, visit the retained cells row by row. A previous band is available on the full tile grid because each decoded value is copied into every position of its footprint. For each guide of the current band, sum **the expanded guide** over the current footprint, with area A. Its guide value is `(sum + A // 2) // A`. Pad to three guides. Form the signed signal `g = (dot(guides, slopes) + 16) // 32`. Averaging affects the prediction alone. Each decoded symbol gives the shifted source word, including the exact error relative to the prediction.

### Encoder choice of slopes

A decoder uses the bytes supplied in the tile. To reproduce the [reference encoder](src/lift.rs), take the compact target and three projected guides. Stack the horizontal and vertical first differences over all adjacent pairs into rows `[dx0, dx1, dx2, dy]` of D. Let `G = transpose(D) D`, with m rows in D. Add `1 + 6m + trace(G) // 1024` to the first three diagonal entries. Retain the first three rows. Right-shift all twelve entries by `max(0, bit_length(maximum_absolute_entry) − 29)`.

Call the first three columns Q and the fourth t. If `det(Q) ≤ 0` use all zeros. Otherwise for each j replace column j of Q by t in a fresh copy U. Compute `32 det(U) / det(Q)`, round to nearest with ties away from zero and clamp to [−127,127]. Use at least 128-bit signed determinant arithmetic. Transmitting this fit lets an encoder inspect the whole tile without introducing any dependency on future pixels at decode time.

## Prediction context

Restart state at every band. Store the decoded shifted words Y, the signal g and an error array E on this compact grid. At index 0 set `E[0] = 0`. At each later index store `Y[i] − med[i]` after decoding. Define

```text
C(v)     = clamp(v, 0, 65535)
S(v)     = clamp(v, −127, 127)
L(v)     = highest set bit index of max(1,v)
M(a,b,c) = clamp(a + b − c, min(a,b), max(a,b))
N(v,e)   = S((32 v + (2^e // 2)) // 2^e)
P(e)     = S(16 (e − 4))
```

For the first cell set `e = 10`, `med = plane = C(g)` and `raw = 0`. Set features 0 through 42 to zero. For all other cells at raster index i use

```text
n = min(32, i − 1)
p = max(0, 4 − n)
e = L((sum(abs(E[i−n .. i])) + 8 p + (n+p) // 2) // (n+p))
```

Read the eight neighbors `W, N, NW, NE, WW, NN, NWW, NNW` at compact stride one. Clamp coordinates at the grid edges. On the top row replace all except WW by W. On the left column below the top row replace all except NE and NN by N. Denote these eight positions by K. At K read the arrays a of Y, b of g, r of `a − b` and d of E. Use g without an index for the current signal. Let `G[j]` be guide j at the current cell, `G[j,K[l]]` at neighbor l.

```text
q     = M(r0,r1,r2)
lin   = r0 + r1 − r2
med   = C(g + q)
plane = C(g + lin)
raw   = M(a0,a1,a2)
ea    = L(max_j abs(aj − raw))
eb    = L(max_j abs(bj − g))
```

For non-origin cells fill features 0 through 42 using j from 0 to 7 for the eight-neighbor blocks and 0 to 2 for guides.

```text
j       N(rj − q,e)
8       N(lin − q,e)
9       N(r0 + r1 − 2 q,e+1)
10      N(abs(r0−r4) + abs(r1−r3) + abs(r2−r6),e+1)
11      N(abs(r1−r5) + abs(r0−r2) + abs(r2−r7),e+1)
12+j    N(dj,e)
20+j    N(aj − raw,ea)
28+j    N(bj − g,eb)
36      N(raw − med,e)
37      N(plane − med,e)
38+j    N(G[j] − M(G[j,K[0]],G[j,K[1]],G[j,K[2]]),e)
41      P(ea)
42      P(eb)
```

For **every** cell, including the origin, set the remaining entries as follows. Brackets around a comparison give 1 for true and 0 for false. x and y are compact coordinates.

```text
43      3 max(0,32−i)
44..46  the three signed slopes in order
47      S(16 (L(med)−10) + (16 med // 2^L(med)))
48      P(e)
49      96 [x=0]
50      96 [y=0]
51+j    96 [band=j] for j from 0 through 12
```

## Integer inference and entropy coding

For each layer compute `z = W x + b` in signed i32. Apply `clamp((z + 2^(s−1)) // 2^s, 0, 127)` componentwise with s = 8 at the first layer and s = 7 at the second. Keep the final four outputs `o0, o1, o2, o3` signed. Compute the following in order, rounding each mix separately. The third and fourth outputs control two competing estimates.

```text
gate(v)    = clamp((v + 64) // 128, 0, 16)
mix(a,b,v) = a + ((8 b − a) gate(v) + 8) // 16
middle     = mix(8 med, plane, o3)
base8      = mix(middle, raw, o2)
mu8        = clamp(base8 + (o0 2^e + 128) // 256, 0, 524280)
level      = clamp(4 e + (o1 + 256) // 512, −16, 63)
center     = (mu8 + 4) // 8
k          = max(0, level // 4 − 2)
frac       = mu8 − 8 center
if k > 0, replace frac with (frac + 4 + 2^(k−1)) // 2^k
sign       = −1 if frac < 0, otherwise 1
row        = 140 expert + 5 (level − 4 k + 16) + abs(frac)
```

Use the [shared symbol grammar](../FORMAT.md#prediction-and-probability-row) with shifted Y as the word, including the 16-bit escape only when required. Decode from the [shared rANS stack](../FORMAT.md#one-byte-normalized-rans-stack). Require `Y ≤ 65535 >> s` for tile shift s. One family contributes its number of bands times its own compact area to the event count. Sum over the three families. The terminal state must be `2^23` with no unread bytes.

After expanding each family, recompute and check both masks. After expanding the entire tile, left-shift every word by the tile shift and check the canonical trailing-zero count. Check the raw CRC on the resulting interleaved bytes. A constant tile typically has one event per band, while a fully occupied 64 × 64 tile has 53,248 events. All side information and rANS bytes count toward the payload length.

## One red sample

This example uses the same location as the [interactive lab](https://eeeericxiao.github.io/swathpack/?lang=en). With the [reader dependencies](REPRODUCE.md) installed, run from the repository root.

```sh
python -m grid.tools.inspect_event web/samples/ridges.swp 128 128 3
python -m grid.tools.inspect_event web/samples/ridges.swp 130 130 8
```

The first command selects B04 at (128,128). Tile 10 occupies bytes [144844,159999). Its 67-byte header gives shift 2, four masks and 33 slopes. The three compact grids have 4,096, 1,089 and 132 cells. This makes `4 × 4096 + 6 × 1089 + 3 × 132 = 23,314` coded events.

1. B04 starts at rank 8,192 after bands 2 and 1. Their first expanded values before restoring the shift are 342 and 384. Slopes 33 and 22 give `(33 × 342 + 22 × 384 + 16) // 32 = 617`. Here `med = plane = 617` and `raw = 0`.
2. Expert 1 returns `mu8 = 3379` and `level = 27`. In original units the predicted value is `3379 × 4 / 8 = 1689.5`. The coder uses center 422, k = 4, positive sign and row 275.
3. State 51,881,141 has slot 9,397 inside [9372,11273), symbol 29 of mass 1,901. The intermediate state 3,009,308 consumes refill byte `55` hexadecimal at absolute offset 149,965. The low four bits give 5. The next state is 48,148,933.
4. The stored word is `(422 + (29−32) × 16 + 5 − 8) × 4 = 1484`. The ideal cost is `log2(32768 / 1901) + 4 ≈ 8.107457` bits. Refill bytes reflect the state of the entire stack. Charging just the one refill byte to this word would miss that distinction.

The tile's ideal costs sum to 120,672.939 bits. The actual entropy payload is 15,088 bytes including the initial state. Its excess over the sum is 31.061 bits, separate from the 67-byte header. The second command finds a repeated B09 value of 1,448 at (130,130). Its 6 × 5 footprint has one coded value anchored at (129,128).

[Automated examples](tests/test_inspect_event.py) replay those exact transitions. The [diagnostic trace](tools/trace.py) used to check WebAssembly stores, in order, u32 mu8, i8 level, u8 expert, u16 mass, u8 literal width, u8 shift, u16 rank, u16 med, u16 raw and u16 plane per interleaved word. Repeated locations have 18 zero bytes. These diagnostics take no space in an archive.
