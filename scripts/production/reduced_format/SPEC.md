# ColliderML reduced tables, format `colliderml-reduced/1`

`schema_version` of a reduced table: the schema version of the standard table it was made from, followed by
`-reduced.1`. For v23 this is `colliderml-release2-v23.1-reduced.1`.

A reduced table is a second copy of a standard v23 table. It holds the same events, the same rows and the same
columns. No row and no column is dropped. Most columns are stored unchanged with a stronger compression. A few
are stored in another form, listed below. The decoder returns the standard schema.

Status: proposal for the v23 freeze. A change of any rule below needs a new suffix (`-reduced.2`).

## 1. Files

```
<version>/parquet/<group>/<object>/<prefix>.<group>.<object>.events<A>-<B>.parquet                  standard
<version>/parquet/reduced/<group>/<object>/<prefix>.reduced.<group>.<object>.events<A>-<B>.parquet   reduced
```

`<A>` and `<B>` are the first and last event of the chunk, zero-padded to seven digits, as for the standard
shards. One reduced shard per standard shard and chunk window. The file name of a reduced shard is never the
name of a standard shard.

Parquet settings: zstd level 9, one row group per `batch_events` events (PU0 100, PU200 10), byte-stream-split
pages for float columns, dictionary pages for the others, no column statistics. One row per event, as in the
standard tables.

Footer keys:

| key | value |
|---|---|
| `schema_version` | `<standard schema_version>-reduced.1` |
| `table` | `<group>/<object>` |
| `column_notes` | JSON, the notes of the standard table and of the added columns |
| `reduced_codec` | JSON, see section 2 |

A PU0 `truth/particles` shard is a link to a v21 file without footer keys. Its reduced copy is a new file with
all four keys, and `source_schema_version` is the v23 one.

## 2. The codec document

`reduced_codec` is what the decoder reads. Nothing else in the decoder depends on the object.

```
{"format": "colliderml-reduced/1",
 "schema_version": "...-reduced.1", "source_schema_version": "...", "table": "reco/calo_cells",
 "geometry_sha256": "<content digest of the lookup>",         only for tables with a geometry prediction
 "canonical_order": "<text>",                                 only for calo_cells and calo_clusters
 "columns": [{"name", "leaf", "depth", "nullable", "codec", ...}, ...]}    standard columns after event_id, in order
```

`leaf` is the Arrow type of the values (`float`, `uint64`, ...), `depth` the number of list levels. The decoded
column has type `list<element: leaf>` nested `depth` times.

| codec | stored as | decoding | loss |
|---|---|---|---|
| `plain` | the column, unchanged | none | none |
| `round_rel` (`bits`) | the column, float32 rounded to `bits` mantissa bits, half to even | none | relative, at most 2^-(bits+1) |
| `round_abs` (`log2_step`) | the column, float32 rounded to a multiple of 2^log2_step, half to even | none | absolute, at most 2^(log2_step-1) |
| `cell_key_delta` | column `cell_key_delta` (uint64) | section 3 | none; fixes the order |
| `residual` (`predictor`) | column `<name>__resid` (int32) | section 4 | none, except the six angle columns |

Rounding keeps NaN, the infinities and zero bit for bit. `round_rel` also keeps subnormal values and a value
whose rounding would overflow.

## 3. Calorimeter cell ids

A cell id is `volume | ix << 32 | iy << 48`: `volume` is the low 32 bits (system, side, module, layer, slice),
`ix` and `iy` are signed 16-bit grid indices. The cell key is

```
key = volume << 32 | (iy ^ 0x8000) << 16 | (ix ^ 0x8000)
```

a bijection of the 64 bits whose unsigned order is (volume, iy, ix) with the indices in signed order.

- `reco/calo_cells`: the cells of an event are stored in ascending key. Every per-cell column moves with its
  cell. `cell_key_delta` holds the key of the first cell of the event, then the step from each cell to the next.
- `reco/calo_clusters`: the `cell_ids` of a cluster are stored in ascending key, coded the same way per cluster.

This is the one thing the reduced copy does not keep: the order of the cells within an event, and the order of
the cell ids within a cluster. Nothing refers to a cell by position. Clusters refer to cells by id. The order of
events, clusters, hits, tracks and of every other list is the standard one. A cell id that occurs twice in an
event or in a cluster stops the conversion.

## 4. Predicted columns

For a `residual` column the converter computes a prediction from other columns of the same row and stores

```
resid = bits(value) - bits(prediction)      modulo 2^32, as int32
```

`bits` is the IEEE 754 pattern of a float32, or the value of a uint8. The decoder adds the residual to its own
prediction. The decoded value is the stored value bit for bit whenever the decoder's prediction has the bits of
the converter's. A poor prediction costs size, never correctness: a cell of a volume the lookup does not list is
predicted as 0 and its residual is the full bit pattern.

| predictor | columns | prediction | reproducible bit for bit |
|---|---|---|---|
| `cell_x`, `cell_y`, `cell_z` | calo_cells x, y, z | origin + ix * ex + iy * ey of the cell's volume | yes |
| `cell_detector` | calo_cells detector | detector code of the cell's volume | yes |
| `hit_x`, `hit_y`, `hit_z` | tracker_hits x, y, z | centre + loc0 * u + loc1 * v of the hit's surface | yes |
| `hit_angle:<column>` | tracker_hits local_eta, local_phi, global_eta, global_phi, eta_angle, phi_angle | the packager's definitions (`postprocessing/utils/hit_angles.py`) from the surface, size_loc0, size_loc1 and the decoded x, y, z | no |
| `energy_from_p_m` | particles and generator_particles energy | sqrt(px^2 + py^2 + pz^2 + mass^2) | yes |

The reproducible predictions use float64 `+`, `*` and `sqrt` element by element, in a fixed order, and one cast
to float32. IEEE 754 fixes the result of each. The angle predictions use `arctan2`, `arcsinh` and `hypot`, whose
last bit may differ between numpy builds. On the platform of the converter the angle columns decode exactly.
They are declared with an absolute bound of 2e-6 (rad, or units of pseudorapidity) to cover other platforms.

## 5. Geometry lookup

`colliderml_reduced/odd_geometry_lut.npz`, built by `build_geometry_lut.py` in the simulation image from the
detector description:

- tracker: 18,824 sensitive surfaces of the ACTS tracking geometry (`simulation/utils/tracker_surfaces.py`):
  key `volume_id << 48 | layer_id << 32 | surface_id`, centre, local axes u and v, thickness, pitch0, pitch1.
- calorimeter: 4,032 sensitive volumes of the DD4hep description: key (low 32 bits of the cell id), origin and the
  two grid steps from `DDRec::CellIDPositionConverter` at grid indices (0, 0), (1, 0), (0, 1), detector code.

The identity of a lookup is its content digest: sha256 over the arrays in a fixed order
(`geometry.content_digest`). The digest is in the footer of every table that uses a geometry prediction
(`calo_cells`, `tracker_hits`), in the packaging config, and in `odd_geometry_lut.npz.sha256`. The decoder
refuses a lookup with another digest. `build_geometry_lut.py --check FILE` regenerates and compares.

Current digest: `e683ff4bee758a340736d571115416f24014c9ba126a5f5b7d6dca7d5ebc283f`.

## 6. Columns

Every column not named here is `plain`: stored unchanged, decoded bit for bit. That covers every id, link,
count, index, category and flag of all ten tables, and every float of `tracks`, `truth_tracks`, `vertices`,
`pfos`, `calo_clusters` and `generator_particles`.

Exact, stored in another form:

| table | columns | codec |
|---|---|---|
| calo_cells | cell_id | cell_key_delta |
| calo_cells | x, y, z, detector | residual |
| calo_clusters | cell_ids | cell_key_delta |
| tracker_hits | x, y, z | residual |
| particles, generator_particles | energy | residual |

Lossy, with the bound the verifier enforces on every value of every chunk:

| table | columns | codec | bound | reason for the bound |
|---|---|---|---|---|
| calo_cells | energy, contrib_energies | round_rel 12 | 1.22e-4 relative | calorimeter resolution is percent level |
| calo_cells | time | round_abs -11 | 0.24 ps | |
| tracker_hits | var_loc0, var_loc1, sum_activation | round_rel 12 | 1.22e-4 relative | a variance and a charge sum |
| tracker_hits | the six angle columns | residual | 2e-6 absolute | platform arithmetic, section 4 |
| tracker_simhits | true_x, true_y, true_z | round_abs -13 | 0.061 um | float32 spacing is 0.06 um at 0.5 to 1 m |
| tracker_simhits | true_time | round_abs -11 | 0.24 ps | |
| tracker_simhits | tpx, tpy, tpz, tE | round_rel 16 | 7.6e-6 relative | |
| tracker_simhits | dE | round_rel 12 | 1.22e-4 relative | |
| particles | vx, vy, vz, perigee_d0, perigee_z0, endpoint_x, endpoint_y, endpoint_z | round_abs -13 | 0.061 um | |
| particles | time | round_abs -11 | 0.24 ps | |
| particles | endpoint_px, endpoint_py, endpoint_pz | round_rel 16 | 7.6e-6 relative | |

Never rounded: the columns a prediction reads (px, py, pz, mass, loc0, loc1), and every float of the six small
tables.

## 7. Conversion and decoding

`convert_reduced.py` converts one shard, or one chunk. The packaging stage calls it for every shard of a chunk
when the package config has the key `reduced_format` (`schema_version`, `geometry_sha256`, `batch_events`,
`compression_level`, `carried`). The reduced shards are outputs of the chunk: same manifest, same promotion.
The conversion is deterministic for fixed versions of pyarrow and numpy. It stops on a column the specification
does not name, on a null entry, on a source footer with another schema version, and on a repeated cell id.

`colliderml_reduced` is the decoder: pyarrow and numpy only, no import from the rest of this repository.

```python
import colliderml_reduced as cr
table = cr.read_table(path)                          # standard schema
table = cr.read_table(path, columns=["x", "y"])      # a subset; inputs of predictions are read as needed
for part in cr.iter_decoded(path): ...               # one table per row group
cr.decode_file(src, dst)                             # a standard-schema parquet file
cr.canonical_cells(standard_table)                   # a standard calo_cells table in the reduced order
```

## 8. Verification

`verify/reduced_roundtrip.py`, run by `chunk_verify.py chunk --reduced` for every chunk, with three results
that the controller requires in the chunk report when the campaign has `reduced_format`:

- `reduced_inventory`: one reduced shard per object and window, footer keys, codec, lookup digest.
- `reduced_roundtrip`: per column, decode(reduced) against the standard shard: same events and order, same list
  lengths, exact columns bit for bit, lossy columns inside the bound. The two calorimeter tables are compared in
  the canonical order. The report carries the maximum and RMS error of every lossy column.
- `reduced_physics`: per-event sums of track parameters, hit sums, cell, cluster and PFO energies and truth sums.

`python verify/reduced_roundtrip.py --selftest` injects faults (a flipped particle id, a flipped link, a changed
cell id, a dropped event row, a dropped simhit, a moved hit, a value outside its bound, scaled cell energies, a
missing shard, another lookup, a wrong schema version, a stray file) and requires the named result to fail.
