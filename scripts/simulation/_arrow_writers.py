"""Attach ACTS-native Arrow + Parquet writers to a Sequencer.

Wraps the ArrowParticleOutputConverter / ArrowSimHitOutputConverter /
ArrowMeasurementOutputConverter / ArrowTrackOutputConverter /
ArrowCaloHitOutputConverter machinery (acts-project/acts PR #5410 lineage,
extended on murnanedaniel/acts tracker-hits-v2 with the Release-2 sim/reco
split: a reco `tracker_hits` table + a truth `tracker_simhits` table linked
by simhit_ids). The converters park
arrow::Table objects on the EventStore; one ParquetWriter then drains
them to ``<output_dir>/<collection>/<event_id>.parquet`` shards using
the ACTS-canonical schemas.

This module is imported only when ``output_parquet_arrow`` is set in the
config, and ``acts.examples.arrow`` is therefore importable — which in
turn requires the ACTS build to be the Arrow-enabled image (see
``docker/acts-arrow/Dockerfile``).
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import acts
from acts import UnitConstants as u

logger = logging.getLogger(__name__)


# ODD volume_id -> detector code of the tracker tables (Release 1 numbering, one code per tracker volume;
# the same table as postprocessing/utils/tracker_tables.TRACKER_VOLUME_DETECTOR_CODES, which packaging applies
# again from volume_id). The volume ids are those of the ODD tracking geometry of the sw:pr-8 image, as read
# back from the hit tables. Until v22 this map was keyed by the volume ids of another geometry build
# (7, 8, 9, 12, 13, 14, 16, 17, 18), which gave 6, 7, 8 for the pixel volumes and 255 for every strip hit.
_ODD_TRACKER_VOLUME_MAP: dict[int, int] = {
    16: 0,  # PixelEndcapNeg
    17: 1,  # PixelBarrel
    18: 2,  # PixelEndcapPos
    23: 3,  # ShortStripEndcapNeg
    24: 4,  # ShortStripBarrel
    25: 5,  # ShortStripEndcapPos
    28: 6,  # LongStripEndcapNeg
    29: 7,  # LongStripBarrel
    30: 8,  # LongStripEndcapPos
}


def add_arrow_writers(
    s: Any,
    *,
    output_dir: Path,
    field: Any,
    tracking_geometry: Any,
    has_reco: bool = True,
    truth_tracks: str | None = None,
    truth_track_particle_matching: str = "truth_track_particle_matching",
    events_per_shard: int = 1000,
    events_per_row_group: int = 1000,
    log_level: Any = None,
) -> None:
    """Attach Arrow output converters + a ParquetWriter to ``s``.

    Pre-conditions on the EventStore (all produced by the existing
    digi_and_reco.py pipeline before this is called):
      - ``simhits``                — SimHitContainer
      - ``particles_simulated``    — SimParticleContainer
      - ``measurements``           — MeasurementContainer
      - ``simhit_measurements_map``— forward sim-hit → measurement map
      - ``measurement_simhits_map``— inverse, needed for tracks
      - ``tracks``                 — TrackContainer (only when has_reco)
      - ``track_particle_matching``— track ↔ truth-particle match

    ``truth_tracks`` optionally names a second TrackContainer (the truth-found
    collection built by _truth_tracking.add_truth_tracking) to emit alongside
    the CKF ``tracks`` table, into a ``truth_tracks/`` shard directory.

    ``events_per_shard`` sets the parquet file granularity; ``events_per_row_group``
    bounds the write buffer *within* a shard. The ParquetWriter defaults
    eventsPerRowGroup to 0, meaning "one row group per file", which would pin peak
    memory to a whole shard's worth of buffered tables — so we always pass it
    explicitly. The (1000, 1000) defaults here reproduce the historical layout
    exactly.

    Measured on 5000 single-muon events at threads=8 (peak RSS in-container):
    row group 100 -> 1.09 GB, row group 5000 (a whole shard) -> 1.93 GB. The buffer
    scales with the row group, so raising events_per_shard to 100k while leaving the
    row group to follow it would be roughly 20x that buffer. Busy events (ttbar,
    pileup) carry far more per event and scale worse. Keep the row group small.
    """
    if not 0 < events_per_row_group <= events_per_shard:
        raise ValueError(
            "events_per_row_group must satisfy 0 < row_group <= shard; got "
            f"row_group={events_per_row_group}, shard={events_per_shard}. The "
            "row group bounds the in-memory write buffer, so it must never "
            "exceed the shard it is buffering into."
        )
    try:
        from acts.arrow import (
            measurementSchema,
            particleSchema,
            simHitSchema,
            trackSchema,
        )
        from acts.examples.arrow import (
            ArrowMeasurementOutputConverter,
            ArrowParticleOutputConverter,
            ArrowSimHitOutputConverter,
            ArrowTrackOutputConverter,
            makeVolumeIdDetectorResolver,
            ParquetWriter,
        )
    except ImportError as e:
        raise RuntimeError(
            "Arrow output requested but acts.examples.arrow is not importable; "
            "this runner needs the Arrow-enabled ACTS image (see "
            "docker/acts-arrow/Dockerfile)."
        ) from e

    if log_level is None:
        log_level = acts.logging.INFO

    detector_resolver = makeVolumeIdDetectorResolver(
        _ODD_TRACKER_VOLUME_MAP, 255
    )

    # Truth perigee (perigee_d0/z0): the tracker-hits-v2 fork wrote nulls; the
    # ColliderML fork from 2026-10 adds RootParticleWriter's truth-to-perigee
    # computation (writeHelixParameters + bField). Feature-detect so older images
    # still run (and keep writing nulls; particles_full then reads particles.root).
    _perigee = (
        {"writeHelixParameters": True, "bField": field}
        if hasattr(ArrowParticleOutputConverter.Config(), "writeHelixParameters")
        else {}
    )
    if not _perigee:
        logger.warning("ArrowParticleOutputConverter has no perigee support in this "
                       "ACTS build: perigee_d0/z0 will be null")
    arr_particles = ArrowParticleOutputConverter(
        level=log_level,
        inputParticles="particles_simulated",
        outputTable="particles_arrow",
        **_perigee,
    )
    s.addAlgorithm(arr_particles)

    # Truth table: one row per sim-hit, ALL sim-hits (re-digitization complete).
    arr_simhits = ArrowSimHitOutputConverter(
        level=log_level,
        inputSimHits="simhits",
        inputParticles="particles_simulated",
        outputTable="tracker_simhits_arrow",
        detectorResolver=detector_resolver,
    )
    s.addAlgorithm(arr_simhits)

    # Reco table: one row per measurement, truth LINKS (particle_ids +
    # simhit_ids) into the particle/tracker_simhits tables. The clusters
    # container is produced by the geometric digitization (parallel to the
    # measurements) and feeds the cluster-shape columns.
    arr_measurements = ArrowMeasurementOutputConverter(
        level=log_level,
        inputMeasurements="measurements",
        inputClusters="clusters",
        inputSimHits="simhits",
        inputParticles="particles_simulated",
        inputSimHitMeasurementsMap="simhit_measurements_map",
        outputTable="tracker_hits_arrow",
        trackingGeometry=tracking_geometry,
        detectorResolver=detector_resolver,
    )
    s.addAlgorithm(arr_measurements)

    collections: dict[str, str] = {
        arr_particles.config.outputTable: "particles",
        arr_simhits.config.outputTable: "tracker_simhits",
        arr_measurements.config.outputTable: "tracker_hits",
    }
    expected: dict[str, Any] = {
        arr_particles.config.outputTable: particleSchema(),
        arr_simhits.config.outputTable: simHitSchema(),
        arr_measurements.config.outputTable: measurementSchema(),
    }

    if has_reco:
        arr_tracks = ArrowTrackOutputConverter(
            level=log_level,
            inputTracks="tracks",
            inputTrackParticleMatching="track_particle_matching",
            inputParticles="particles_simulated",
            inputMeasurementSimHitsMap="measurement_simhits_map",
            outputTable="tracks_arrow",
        )
        s.addAlgorithm(arr_tracks)
        collections[arr_tracks.config.outputTable] = "tracks"
        expected[arr_tracks.config.outputTable] = trackSchema()

    # Truth-found tracks: same schema, separate table. The hit-to-track
    # assignment comes from truth; the fit itself sees no truth (see
    # _truth_tracking.add_truth_tracking).
    if truth_tracks is not None:
        arr_truth_tracks = ArrowTrackOutputConverter(
            level=log_level,
            inputTracks=truth_tracks,
            inputTrackParticleMatching=truth_track_particle_matching,
            inputParticles="particles_simulated",
            inputMeasurementSimHitsMap="measurement_simhits_map",
            outputTable="truth_tracks_arrow",
        )
        s.addAlgorithm(arr_truth_tracks)
        collections[arr_truth_tracks.config.outputTable] = "truth_tracks"
        expected[arr_truth_tracks.config.outputTable] = trackSchema()

    # Calo: digi_and_reco.py wires EDM4hepCaloHitInputConverter upstream
    # (gated on the same output_parquet_arrow flag) to park "calo_hits" on
    # the EventStore. Emit it to parquet so it can be validated against v1.
    try:
        from acts.arrow import caloHitSchema
        from acts.examples.arrow import ArrowCaloHitOutputConverter
        arr_calo = ArrowCaloHitOutputConverter(
            level=log_level,
            inputCaloHits="calo_hits",
            outputTable="calo_hits_arrow",
        )
        s.addAlgorithm(arr_calo)
        collections[arr_calo.config.outputTable] = "calo_hits"
        expected[arr_calo.config.outputTable] = caloHitSchema()
    except (ImportError, AttributeError) as e:
        logger.info("Skipping Arrow calo writer (not available): %s", e)

    s.addWriter(
        ParquetWriter(
            level=log_level,
            outputDir=str(output_dir),
            collections=collections,
            expectedSchemas=expected,
            eventsPerShard=events_per_shard,
            eventsPerRowGroup=events_per_row_group,
        )
    )
    logger.info(
        "Arrow writers attached: %s -> %s (%d events/shard, %d events/row group)",
        list(collections.keys()),
        output_dir,
        events_per_shard,
        events_per_row_group,
    )
