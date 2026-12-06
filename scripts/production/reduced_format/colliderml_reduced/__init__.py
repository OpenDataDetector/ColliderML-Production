"""Reader of the ColliderML reduced tables (pyarrow and numpy only). See decode.py and SPEC.md."""
from .decode import (FORMAT, ReducedFormatError, canonical_cells, canonical_clusters, codec_of, decode_file,
                     decode_table, iter_decoded, load_geometry, read_table, standard_schema)
from .geometry import Geometry

__all__ = ["FORMAT", "Geometry", "ReducedFormatError", "canonical_cells", "canonical_clusters", "codec_of",
           "decode_file", "decode_table", "iter_decoded", "load_geometry", "read_table", "standard_schema"]
