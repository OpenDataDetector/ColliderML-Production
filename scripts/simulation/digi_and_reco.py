import os
import time
from pathlib import Path
import acts
import acts.examples
import acts.examples.edm4hep
from acts.examples import Sequencer
from acts.examples.odd import getOpenDataDetector, getOpenDataDetectorDirectory
from acts.examples.simulation import (
    addDigitization,
    addSimParticleSelection,
    addDigiParticleSelection,
    ParticleSelectorConfig,
)
from acts.examples.reconstruction import (
    addSeeding,
    SeedingAlgorithm,
    SeedFinderConfigArg,
    SeedFinderOptionsArg,
    addCKFTracks,
    addVertexFitting,
    addAmbiguityResolution,
    addAmbiguityResolutionML,
    addScoreBasedAmbiguityResolution,
    addTrackWriters,
    VertexFinder,
    TrackSelectorConfig,
    CkfConfig,
    AmbiguityResolutionConfig,
    AmbiguityResolutionMLConfig,
    ScoreBasedAmbiguityResolutionConfig,
)
import traceback
from utils.app_logging import setup_logging, TimingRecorder
from utils.config import create_base_parser, load_config, hash_seed_string
from utils.vertex_link_support import want_vertex_track_links
from utils.seed_settings import resolve_sigma_scattering, sigma_readback_matches
from contextlib import contextmanager
import math
from acts.examples.edm4hep import (
    EDM4hepSimInputConverter,
    PodioReader,
    EDM4hepTrackOutputConverter,
    PodioWriter,
)

u = acts.UnitConstants

# LOG_LEVEL = acts.logging.DEBUG
# LOG_LEVEL = acts.logging.INFO
# LOG_LEVEL = acts.logging.ERROR
LOG_LEVEL = acts.logging.FATAL


EVENT_TRACKS_NAME = "acts_tracks.root"   # written with output_event_tracks, read by pandora_reco


def import_event_io(config, name):
    """The compiled modules of image/event_io: from the image, or from the directory event_io_dir names."""
    import importlib
    import sys
    d = getattr(config, "event_io_dir", None)
    if d and str(Path(d) / "acts") not in sys.path:
        sys.path.insert(0, str(Path(d) / "acts"))
    return importlib.import_module(name)


def _sha256(path):
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _write_json(path, obj):
    import json
    tmp = Path(str(path) + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, sort_keys=True, default=str) + "\n")
    os.replace(tmp, path)


def _field_bz_tesla(field):
    """Bz of an ACTS magnetic field provider at the origin, in tesla (None if unreadable)."""
    try:
        cache = field.makeCache(acts.MagneticFieldContext())
        return float(field.getField(acts.Vector3(0.0, 0.0, 0.0), cache)[2] / u.T)
    except Exception:
        return None


def _add_seeding_v23(s, trackingGeometry, field, seed_bz_tesla, seed_min_pt_gev,
                     config, oddSeedingSel, seeds_root_dir, seed_sigma_scattering):
    """GridTriplet seeding as in production, with the seed-finder field, minPt and sigmaScattering explicit."""
    addSeeding(
        s,
        trackingGeometry,
        field,
        seedingAlgorithm=SeedingAlgorithm.GridTriplet,
        particleHypothesis=acts.ParticleHypothesis.pion,
        seedFinderOptionsArg=SeedFinderOptionsArg(
            beamPos=(0.0, 0.0),
            bFieldInZ=seed_bz_tesla * u.T,
        ),
        seedFinderConfigArg=SeedFinderConfigArg(
            r=(33 * u.mm, 200 * u.mm),
            # kills efficiency at |eta|~2
            deltaR=(1 * u.mm, 300 * u.mm),
            collisionRegion=(-250 * u.mm, 250 * u.mm),
            z=(-2000 * u.mm, 2000 * u.mm),
            maxSeedsPerSpM=getattr(config, 'num_seeds_per_spm', 5),
            # 5 for every config without the key; v23: 7.5 (PU0) and 5 (PU200), explicit in both configs
            # (utils/seed_settings.py, validated finite and positive, read back below)
            sigmaScattering=seed_sigma_scattering,
            radLengthPerSeed=0.1,
            minPt=seed_min_pt_gev * u.GeV,
            # Seed acceptance in transverse impact parameter. 3 mm is the
            # benchmark value used by hard_scatter and full_pileup and must
            # stay that way for them. The drift_beamspot gun spreads vertices
            # uniformly over +-5 mm in x and y, so |d0| reaches 7.1 mm at the
            # box corners: at 3 mm the CKF efficiency there is 0.97 inside
            # 2 mm, 0.65 at 3 mm and 0.09 at 5 mm, i.e. ~40% of particles are
            # outside seed acceptance by construction. Config-driven so that
            # campaign can widen it without touching the benchmark.
            impactMax=getattr(config, "seed_impact_max", 3.0) * u.mm,
            zBinEdges=[-1600, -1000, -600, 0, 600, 1000, 1600],
        ),
        initialSigmas=[
            1 * u.mm,
            1 * u.mm,
            1 * u.degree,
            1 * u.degree,
            0.1 * u.e / u.GeV,
            1 * u.ns,
        ],
        initialSigmaQoverPt=0.1 * u.e / u.GeV,
        initialSigmaPtRel = 0.1,
        initialVarInflation = [1e0, 1e0, 1e0, 1e0, 1e0, 1e0],
        geoSelectionConfigFile=oddSeedingSel,
        outputDirRoot=seeds_root_dir,
    )


def parse_args():
    """Parse command line arguments"""
    parser = create_base_parser("Digitization and reconstruction for ACTS")
    parser.add_argument(
        "--input-file",
        help="Input EDM4hep file (default: {output_dir}/edm4hep.root)",
        type=Path,
        default=None
    )
    parser.add_argument(
        "--digi-config",
        help="Digitization configuration file",
        type=Path,
        default=None
    )
    parser.add_argument(
        "--material-config",
        help="Material map configuration file",
        type=Path,
        default=None
    )
    parser.add_argument(
        "--ambi-solver",
        help="Ambiguity solver to use",
        choices=["greedy", "scoring", "ML"],
        default=None
    )
    parser.add_argument(
        "--ambi-config",
        help="Score Based ambiguity resolution config",
        type=Path,
        default=None
    )
    parser.add_argument(
        "--output-root",
        help="Write ROOT output files (default: True)",
        action="store_true",
        default=True
    )
    parser.add_argument(
        "--digi",
        help="Run digitization",
        action="store_true",
        default=None
    )
    parser.add_argument(
        "--reco",
        help="Run reconstruction",
        action="store_true",
        default=None
    )
    
    parser.add_argument(
        "--vertexing",
        help="Run vertexing",
        action="store_true",
        default=None
    )

    parser.add_argument(
        "--threads",
        help="Number of threads to use",
        type=int,
        default=None
    )

    return parser.parse_args()

def _truth_primary(truth_track_outputs, which):
    """Pick the truth track collection to write to parquet.

    KF wins when both fitters ran, so the parquet table is always comparable to
    the CKF collection (same fitter). Returns None when truth tracking is off.
    """
    for fitter in ("kf", "gx2f"):
        name = truth_track_outputs.get(f"{fitter}_{which}")
        if name:
            return name
    return None


def setup_acts_reconstruction(input_path, output_dir, config, rnd, logger=None):
    """Configure ACTS reconstruction chain"""
    logger = logger or setup_logging("ACTSReco")
    # Filled below and written to <run>/digi_provenance.json by main(): values read
    # back from the configured algorithms, not from the config file.
    readback = {}

    # Create sequencer. outputDir makes the sequencer write timing.csv (wall time
    # per algorithm, summed over events and threads) into the run directory; this
    # is the per-algorithm CPU record used for the vertexing cost.
    s = Sequencer(
        numThreads=config.threads if config.threads is not None else 1,
        events=config.events,
        logLevel=LOG_LEVEL,
        trackFpes=False,
        outputDir=str(output_dir),
    )
    
    # Get detector and field. The geometry dir overrides the ACTS-bundled ODD so ACTS
    # tracking runs on the SAME tracker as the sim. Source: config.odd_geo_dir, else the
    # ODD_GEO_DIR env var, else the ACTS-bundled ODD. The dir must hold xml/,
    # data/odd-material-maps.root and config/odd-{digi-smearing,seeding}-config.json
    # (e.g. /opt/odd in sw:pr-4, which carries all three for ODD v6.0.2).
    _geo_override = getattr(config, "odd_geo_dir", None) or os.environ.get("ODD_GEO_DIR")
    geoDir = Path(_geo_override) if _geo_override else getOpenDataDetectorDirectory()

    # Granular control of ROOT output and performance writers
    output_particles_root = getattr(config, "output_particles_root", False)
    output_simhits_root = getattr(config, "output_simhits_root", False)
    output_measurements_root = getattr(config, "output_measurements_root", False)
    output_seeds_root = getattr(config, "output_seeds_root", False)
    output_spacepoints_root = getattr(config, "output_spacepoints_root", False)

    ckf_root_output = getattr(config, "ckf_root_output", False)
    ambi_root_output = getattr(config, "ambi_root_output", False)

    ckf_finding_performance = getattr(config, "ckf_finding_performance", False)
    ckf_fitting_performance = getattr(config, "ckf_fitting_performance", False)
    ambi_finding_performance = getattr(config, "ambi_finding_performance", False)
    ambi_fitting_performance = getattr(config, "ambi_fitting_performance", False)
    
    # Load material map
    material_config = getattr(config, 'material_config', None)
    oddMaterialMap = (
        geoDir / f"data/{material_config}"
        if material_config
        else geoDir / "data/odd-material-maps.root"
    )

    # Tracker digitisation. GEOMETRIC is mandatory for every ColliderML dataset:
    # real segmentation + charge deposition + clustering, so hits carry cluster
    # size, channel count, charge and incidence angles, and their resolution
    # follows pitch and incidence angle. The Gaussian-smearing alternative is a
    # gross simplification (fixed per-volume sigma, no clusters, no merged hits)
    # and must not be used for published data.
    #
    # The default below WAS smearing until 2026-09-11, which silently applied it
    # to any config that omitted the key. The whole drift_beamspot campaign
    # (402M muon events + 1M ttbar) and full_pileup_mini_pilot/ttbar were
    # digitised that way; every other campaign set the geometric file explicitly.
    digi_config = getattr(config, 'digi_config', None)
    if digi_config:
        dc_path = Path(digi_config)
        oddDigiConfig = dc_path if dc_path.is_file() else (geoDir / f"config/{digi_config}")
    else:
        oddDigiConfig = geoDir / "config/odd-digi-geometric-config.json"
        logger.warning(
            "digi_config not set; defaulting to the GEOMETRIC config %s. Set it "
            "explicitly in the config so the choice is recorded with the dataset.",
            oddDigiConfig,
        )
    if "smearing" in str(oddDigiConfig):
        logger.warning(
            "digi_config is a SMEARING config (%s): no clusters, fixed per-volume "
            "resolution. This is not acceptable for published ColliderML data.",
            oddDigiConfig,
        )
    logger.info("Tracker digitisation config: %s", oddDigiConfig)

    oddSeedingSel = geoDir / "config/odd-seeding-config.json"
    oddMaterialDeco = acts.IMaterialDecorator.fromFile(oddMaterialMap)
    
    # Get detector
    detector = getOpenDataDetector(
        odd_dir=geoDir,
        materialDecorator=oddMaterialDeco
    )
    trackingGeometry = detector.trackingGeometry()
    field = detector.field
    
    # Configure EDM4hep reader and converter
    # Step 1: PodioReader to read the EDM4hep file
    podioReader = PodioReader(
        level=LOG_LEVEL,
        inputPath=str(input_path),
        outputFrame="events",
        category="events",
    )
    s.addReader(podioReader)
    
    # Step 2: EDM4hepSimInputConverter algorithm to convert EDM4hep data to ACTS format
    want_arrow = getattr(config, "output_parquet_arrow", False)
    # Only the Arrow-enabled ACTS build supports outputMCParticleMap (PR #5410);
    # pass it solely when we need the native parquet path so the legacy image's
    # converter signature is untouched.
    # Feature-detect: the colliderml fork's converter had outputMCParticleMap
    # (feeding the calo truth path); the tracker-hits-v2 rebase dropped it along
    # with the whole calo input/output machinery (#5441 not re-applied).
    _supports_mcmap = want_arrow and hasattr(
        EDM4hepSimInputConverter.Config(), "outputMCParticleMap"
    )
    _sim_extra = (
        {"outputMCParticleMap": "mcparticle_index_map"} if _supports_mcmap else {}
    )
    edm4hepConverter = EDM4hepSimInputConverter(
        level=LOG_LEVEL,
        inputFrame="events",
        inputSimHits=[
            "PixelBarrelReadout",
            "PixelEndcapReadout",
            "ShortStripBarrelReadout",
            "ShortStripEndcapReadout",
            "LongStripBarrelReadout",
            "LongStripEndcapReadout"
        ],
        outputParticlesGenerator="particles_input",
        outputParticlesSimulation="particles_simulated",
        outputSimHits="simhits",
        outputSimVertices="simvertices",
        dd4hepDetector=detector,
        trackingGeometry=trackingGeometry,
        sortSimHitsInTime=False,
        # particleRMax=1080 * u.mm,
        # particleZ=(-3030 * u.mm, 3030 * u.mm),
        # particlePtMin=150 * u.MeV,
        particleRMax=None,
        particleZ=(None, None),
        particlePtMin=None,
        **_sim_extra,
    )
    s.addAlgorithm(edm4hepConverter)
    s.addWhiteboardAlias("particles", edm4hepConverter.config.outputParticlesSimulation)

    # Calo hits for the native Arrow path: read SimCalorimeterHit collections
    # from the same podio frame and resolve contributors through the
    # MCParticle index map (PR #5441). Detector codes match v1's
    # CALO_DETECTOR_CODES (scripts/postprocessing/utils/detector_enums.py) so
    # the parquet `detector` enum is identical to convert_all.py output.
    if want_arrow and not hasattr(acts.examples.edm4hep, "EDM4hepCaloHitInputConverter"):
        logger.warning(
            "This ACTS build has no EDM4hepCaloHitInputConverter (tracker-hits-v2 "
            "dropped the #5441 calo machinery) - skipping native calo parquet; "
            "use convert_calo_digi.py on the Pandora reco output instead.")
    elif want_arrow:
        _cc = acts.examples.edm4hep.CaloCollectionDetectorCodes
        caloConverter = acts.examples.edm4hep.EDM4hepCaloHitInputConverter(
            level=LOG_LEVEL,
            inputFrame="events",
            inputCaloHitCollections=[
                "ECalBarrelCollection",
                "ECalEndcapCollection",
                "HCalBarrelCollection",
                "HCalEndcapCollection",
            ],
            inputMCParticleMap="mcparticle_index_map",
            outputCaloHits="calo_hits",
            caloDetectorCodesByCollectionName={
                "ECalBarrelCollection": _cc.barrel(10),
                "ECalEndcapCollection": _cc.endcap(9, 11),
                "HCalBarrelCollection": _cc.barrel(13),
                "HCalEndcapCollection": _cc.endcap(12, 14),
            },
        )
        s.addAlgorithm(caloConverter)
    
    # Add sim particle selection (filters particles from simulation)
    if not getattr(config, 'output_all_particles', False):
        particle_selection_config = ParticleSelectorConfig(
            rho=(0.0, 1080 * u.mm),
            absZ=(0.0, 3.03 * u.m),
            pt=(150 * u.MeV, None),
        )
    else:
        particle_selection_config = ParticleSelectorConfig()

    addSimParticleSelection(
        s,
        particle_selection_config,
    )
    
    # Add digitization if enabled
    digi_enabled = getattr(config, 'digi', True)  # Default True
    if digi_enabled:
        logger.info("Adding digitization")
        # ROOT output for digitized measurements (purely controlled by config flag)
        measurements_root_dir = output_dir if output_measurements_root else None

        addDigitization(
            s,
            trackingGeometry,
            field,
            digiConfigFile=oddDigiConfig,
            outputDirRoot=measurements_root_dir,
            outputDirCsv=None,
            rnd=rnd,
            logLevel=LOG_LEVEL,
        )

        def make_geoid(vol=None, lay=None):
            geoid = acts.GeometryIdentifier()
            if vol is not None:
                geoid.volume = vol
            if lay is not None:
                geoid.layer = lay
            return geoid

        measurementCounter = acts.examples.ParticleSelector.MeasurementCounter()
        # At least 3 hits in the pixels (min=3, max=unlimited)
        measurementCounter.addCounter(
            [
                make_geoid(16),
                make_geoid(17),
                make_geoid(18),
            ],
            3,
            2**31 - 1,
        )
        
        # Add digi particle selection (filters particles with sufficient measurements)
        # Reconstruction eligibility floor. Config-driven since the log-uniform
        # muon campaign (gun floor 0.9 GeV needs a gate below it); default is the
        # historical 0.999 so every existing config is byte-identical in behaviour.
        digi_pt_min = getattr(config, "digi_particle_pt_min", 0.999)
        addDigiParticleSelection(
            s,
            ParticleSelectorConfig(
                rho=(0.0, 24 * u.mm),
                absZ=(0.0, 1.0 * u.m),
                eta=(-3.0, 3.0),
                pt=(digi_pt_min * u.GeV, None),
                measurements=(6, None),
                removeNeutral=True,
                removeSecondaries=False,
                nMeasurementsGroupMin=measurementCounter,
            ),
        )
    
    # Add spacepoint creation if enabled
    spacepoints_enabled = getattr(config, 'spacepoints', False)  # Default False
    if spacepoints_enabled and digi_enabled:
        logger.info("Adding spacepoint creation and writing")
        
        # Get geometry selection file from config
        spacepoint_geo_config = getattr(config, 'spacepoint_geometry_selection', None)
        if not spacepoint_geo_config:
            logger.error("spacepoints enabled but 'spacepoint_geometry_selection' not specified in config")
            raise ValueError("spacepoint_geometry_selection must be specified in config when spacepoints=True")
        
        spGeometrySelection = Path(spacepoint_geo_config)
        if not spGeometrySelection.exists():
            logger.error(f"Spacepoint geometry selection file not found: {spGeometrySelection}")
            raise FileNotFoundError(f"Spacepoint geometry selection file not found: {spGeometrySelection}")
        
        # Add SpacePointMaker algorithm
        s.addAlgorithm(
            acts.examples.SpacePointMaker(
                level=LOG_LEVEL,
                trackingGeometry=trackingGeometry,
                inputMeasurements="measurements",
                outputSpacePoints="spacepoints",
                stripGeometrySelection=acts.examples.readJsonGeometryList(
                    str(spGeometrySelection)
                ),
            )
        )
        
        # Write spacepoints to ROOT if requested
        if output_spacepoints_root:
            s.addWriter(
                acts.examples.root.RootSpacepointWriter(
                    level=LOG_LEVEL,
                    inputSpacepoints="spacepoints",
                    inputMeasurementParticlesMap="measurement_particles_map",
                    filePath=str(output_dir / "spacepoints.root"),
                )
            )
    
    # Add reconstruction components if enabled
    reco_enabled = getattr(config, "reco", False)  # Default False
    # Names of the truth-found track collections, populated only when
    # truth_tracking is enabled below. Empty means "no truth tracks this run".
    truth_track_outputs = {}
    if reco_enabled:
        logger.info("Adding reconstruction chain")
        # Add seeding
        # ROOT output for seeding performance (purely controlled by config flag)
        seeds_root_dir = output_dir if output_seeds_root else None

        # Magnetic field assumed by the seed finder. The ACTS seeding algorithms
        # (GridTripletSeedingAlgorithm here) take their own constant bFieldInZ and
        # do NOT read `field`; their default is 2 T, while the ODD solenoid used by
        # ddsim (and `field`, the EDM4hep track converter and Pandora) is 3 T. With
        # 2 T the seed finder converts curvature to pT with the wrong scale, so the
        # minPt = 0.5 GeV cut acts at 0.75 GeV and the scattering window is
        # mis-sized. All releases up to v22 ran with that 2 T default.
        # `seeding_bfield_tesla` sets it ("detector" = the detector field at the origin).
        # A config without the key keeps the historical behaviour (ACTS default 2 T, as
        # Release 1 and v20-v22 ran), so old configs reproduce; the log warns about it.
        # `seeding_require_detector_match: true` (v23) fails the run unless the detector
        # field is readable and equal to the seed-finder field within 1e-3 T.
        detector_bz_tesla = _field_bz_tesla(field)
        seeding_bfield_tesla = getattr(config, "seeding_bfield_tesla", None)
        if seeding_bfield_tesla == "detector":
            if detector_bz_tesla is None:
                raise RuntimeError("seeding_bfield_tesla: detector, but the detector field is unreadable")
            seed_bz_tesla = detector_bz_tesla
            seed_bz_source = "detector field at origin"
        elif seeding_bfield_tesla is not None:
            seed_bz_tesla = float(seeding_bfield_tesla)
            seed_bz_source = "config seeding_bfield_tesla"
        else:
            seed_bz_tesla = 2.0
            seed_bz_source = "no seeding_bfield_tesla in config: ACTS default 2 T (v22 and earlier)"
        if not (math.isfinite(seed_bz_tesla) and math.isfinite(float(getattr(config, "seed_min_pt_gev", 0.5)))):
            raise RuntimeError("seed-finder field or minPt is not finite")
        if getattr(config, "seeding_require_detector_match", False):
            if detector_bz_tesla is None or not math.isfinite(detector_bz_tesla):
                raise RuntimeError("seeding_require_detector_match: detector field at the origin is unreadable")
            if abs(seed_bz_tesla - detector_bz_tesla) > 1e-3:
                raise RuntimeError(
                    f"seeding_require_detector_match: seed-finder field {seed_bz_tesla} T != detector {detector_bz_tesla} T")
        # Seed-finder pT cut (in the seed finder's own field). 0.5 GeV is the
        # production value; config-driven for the v23 seeding studies only.
        seed_min_pt_gev = float(getattr(config, "seed_min_pt_gev", 0.5))
        # Seed-finder scattering tolerance: validated (number, finite, > 0; a look-alike key refuses), 5 when the
        # config has no seed_sigma_scattering (historical configs); v23 configs: 7.5 PU0, 5 PU200 (explicit).
        seed_sigma_scattering, seed_sigma_source = resolve_sigma_scattering(vars(config))
        logger.info(
            "Seeding: seed-finder bFieldInZ = %.4f T (%s); detector field Bz at "
            "origin = %s T; seed minPt = %.3f GeV; maxSeedsPerSpM = %d; sigmaScattering = %g (%s)",
            seed_bz_tesla,
            seed_bz_source,
            "n/a" if detector_bz_tesla is None else f"{detector_bz_tesla:.4f}",
            seed_min_pt_gev,
            int(getattr(config, "num_seeds_per_spm", 5)),
            seed_sigma_scattering,
            seed_sigma_source,
        )
        if seed_sigma_source.startswith("no "):
            logger.warning("Seeding: %s", seed_sigma_source)
        if detector_bz_tesla is not None and abs(seed_bz_tesla - detector_bz_tesla) > 0.01 * abs(detector_bz_tesla):
            logger.warning(
                "Seeding: seed-finder field %.4f T differs from the detector field "
                "%.4f T; the effective seed pT threshold is %.3f GeV",
                seed_bz_tesla,
                detector_bz_tesla,
                seed_min_pt_gev * detector_bz_tesla / seed_bz_tesla,
            )

        # Capture the seeding algorithm addSeeding builds, so its configured
        # bFieldInZ / minPt are read back from the algorithm itself (a config typo
        # or an ignored keyword would otherwise go unnoticed).
        _seed_algs = []
        _orig_grid = acts.examples.GridTripletSeedingAlgorithm

        def _capture_grid(*a, **kw):
            alg = _orig_grid(*a, **kw)
            _seed_algs.append(alg)
            return alg

        acts.examples.GridTripletSeedingAlgorithm = _capture_grid
        try:
            _add_seeding_v23(
                s, trackingGeometry, field, seed_bz_tesla, seed_min_pt_gev,
                config, oddSeedingSel, seeds_root_dir, seed_sigma_scattering,
            )
        finally:
            acts.examples.GridTripletSeedingAlgorithm = _orig_grid
        if len(_seed_algs) != 1:
            raise RuntimeError(f"expected 1 GridTripletSeedingAlgorithm, captured {len(_seed_algs)}")
        _sc = _seed_algs[0].config
        readback["seed_finder_bFieldInZ_T"] = float(_sc.bFieldInZ / u.T)
        readback["seed_finder_minPt_GeV"] = float(_sc.minPt / u.GeV)
        readback["seed_finder_maxSeedsPerSpM"] = int(_sc.maxSeedsPerSpM)
        readback["seed_finder_sigmaScattering"] = float(_sc.sigmaScattering)
        readback["seed_sigma_scattering_configured"] = seed_sigma_scattering
        readback["seed_sigma_scattering_source"] = seed_sigma_source
        readback["detector_Bz_origin_T"] = detector_bz_tesla
        readback["seed_field_source"] = seed_bz_source
        logger.info(
            "Seeding read-back: GridTripletSeedingAlgorithm bFieldInZ = %.6f T, minPt = %.4f GeV, sigmaScattering = %g",
            readback["seed_finder_bFieldInZ_T"], readback["seed_finder_minPt_GeV"],
            readback["seed_finder_sigmaScattering"],
        )
        if not all(math.isfinite(readback[k]) for k in ("seed_finder_bFieldInZ_T", "seed_finder_minPt_GeV")):
            raise RuntimeError(f"non-finite seeding read-back: {readback}")
        if abs(readback["seed_finder_bFieldInZ_T"] - seed_bz_tesla) > 1e-6:
            raise RuntimeError(
                f"seed finder bFieldInZ read back as {readback['seed_finder_bFieldInZ_T']} T, "
                f"configured {seed_bz_tesla} T"
            )
        # minPt is stored as float32 in the algorithm config: compare at 1e-6 relative
        if abs(readback["seed_finder_minPt_GeV"] - seed_min_pt_gev) > 1e-6 * max(1.0, seed_min_pt_gev):
            raise RuntimeError(
                f"seed finder minPt read back as {readback['seed_finder_minPt_GeV']} GeV, configured {seed_min_pt_gev} GeV")
        if readback["seed_finder_maxSeedsPerSpM"] != int(getattr(config, "num_seeds_per_spm", 5)):
            raise RuntimeError("seed finder maxSeedsPerSpM read back differs from num_seeds_per_spm")
        if not sigma_readback_matches(seed_sigma_scattering, readback["seed_finder_sigmaScattering"]):
            raise RuntimeError(
                f"seed finder sigmaScattering read back as {readback['seed_finder_sigmaScattering']}, "
                f"configured {seed_sigma_scattering}")

        # Shared by the CKF and (optionally) the truth-found track collection, so
        # the two have identical acceptance and any difference between them is
        # attributable to track finding rather than to selection.
        trackSelectorConfig = TrackSelectorConfig(
            pt=(0.7 * u.GeV, None),
            absEta=(None, 3.5),
            nMeasurementsMin=6,
            maxHolesAndOutliers=3,
        )

        # Add CKF tracking (no ROOT writers here; handled explicitly below)
        addCKFTracks(
            s,
            trackingGeometry,
            field,
            trackSelectorConfig=trackSelectorConfig,
            ckfConfig=CkfConfig(
                chi2CutOffMeasurement=15.0,
                chi2CutOffOutlier=25.0,
                numMeasurementsCutOff=1,
                seedDeduplication=True,
                stayOnSeed=True,
            ),
            twoWay=True,
            # Disable internal ROOT/CSV writers; we add them explicitly below
            outputDirRoot=None,
            writeCovMat=False,
            writeTrackStates=False,
            writeTrackSummary=False,
            writePerformance=False,
        )

        # Optional truth-found track collection, in the same pass. Truth informs
        # the hit-to-track assignment only; the fit is seeded from a geometric
        # three-point estimate off real space points (see _truth_tracking).
        if getattr(config, "truth_tracking", False):
            from _truth_tracking import add_truth_tracking

            truth_track_outputs = add_truth_tracking(
                s,
                tracking_geometry=trackingGeometry,
                field=field,
                track_selector_config=trackSelectorConfig,
                # addSeeding (above) created these with an empty prefix.
                selected_particles="particles_selected",
                space_points="spacepoints",
                # Same initial uncertainties the CKF path uses.
                initial_sigmas=[
                    1 * u.mm,
                    1 * u.mm,
                    1 * u.degree,
                    1 * u.degree,
                    0.1 * u.e / u.GeV,
                    1 * u.ns,
                ],
                initial_sigma_qoverpt=0.1 * u.e / u.GeV,
                initial_sigma_ptrel=0.1,
                initial_var_inflation=[1e0, 1e0, 1e0, 1e0, 1e0, 1e0],
                particle_hypothesis=acts.ParticleHypothesis.pion,
                # Seed window: unbounded by default so the bottom space point is
                # the innermost hit (see _truth_tracking for the measured loss
                # with ACTS' 200/500 mm defaults). Override per config if needed.
                delta_r=tuple(getattr(config, "truth_tracking_delta_r", (10.0, 1.0e6))),
                abs_delta_z=tuple(
                    getattr(config, "truth_tracking_abs_delta_z", (0.0, 1.0e6))
                ),
                fitter=getattr(config, "truth_tracking_fitter", "kf"),
                # Default ON: a GX2F pre-fit over the full hit list seeds the KF
                # instead of the three-point helix estimate. Set the key to null
                # (or "none") in a config to fall back to the plain single fit.
                prefit=getattr(config, "truth_tracking_prefit", "gx2f"),
                prefit_var_inflation=getattr(
                    config, "truth_tracking_prefit_var_inflation", None
                ),
                # GX2F prefit iteration limit. 5 is the ACTS example default and
                # is exactly the value at which a non-converged fit is returned
                # silently; see _truth_tracking for the measured damage.
                prefit_n_update_max=int(
                    getattr(config, "truth_tracking_prefit_updates", 5)
                ),
                log_level=LOG_LEVEL,
            )

            # Optional ROOT track summary for the truth-found tracks, WITH the
            # fitted covariance (the parquet track table carries none). Debug
            # aid for pull studies; off in production.
            if getattr(config, "truth_tracking_root_summary", False):
                _tt = _truth_primary(truth_track_outputs, "tracks")
                _tm = _truth_primary(truth_track_outputs, "matching")
                s.addWriter(
                    acts.examples.root.RootTrackSummaryWriter(
                        level=LOG_LEVEL,
                        inputTracks=_tt,
                        inputParticles="particles_selected",
                        inputTrackParticleMatching=_tm,
                        filePath=str(output_dir / "tracksummary_truth.root"),
                        treeName="tracksummary",
                        writeCovMat=True,
                    )
                )

        # Optional ROOT output & performance writers for CKF stage
        if ckf_root_output or ckf_finding_performance or ckf_fitting_performance:
            addTrackWriters(
                s,
                name="ckf",
                tracks="tracks",  # CKF alias
                outputDirCsv=None,
                outputDirRoot=output_dir,
                writeSummary=ckf_root_output,
                writeStates=False,
                writeFitterPerformance=ckf_fitting_performance,
                writeFinderPerformance=ckf_finding_performance,
                logLevel=LOG_LEVEL,
                writeCovMat=getattr(config, "performance_metrics", False),
            )
        
        # Add ambiguity resolution
        ambi_solver = getattr(config, "ambi_solver", "greedy")  # Default greedy
        ambi_config = getattr(config, "ambi_config", None)
        
        if ambi_solver == "ML":
            addAmbiguityResolutionML(
                s,
                config=AmbiguityResolutionMLConfig(
                    maximumSharedHits=3,
                    maximumIterations=1000000,
                    nMeasurementsMin=7,
                ),
                # Disable internal ROOT writers; handled explicitly below
                outputDirRoot=None,
                writeTrackSummary=False,
                writeTrackStates=False,
                writePerformance=False,
                writeCovMat=False,
                onnxModelFile=str(ambi_config),
            )
            ambi_name = "ambiML"
        elif ambi_solver == "scoring":
            addScoreBasedAmbiguityResolution(
                s,
                config=ScoreBasedAmbiguityResolutionConfig(
                    minScore=0,
                    maxShared=2,
                    maxSharedTracksPerMeasurement=2
                ),
                # Disable internal ROOT writers; handled explicitly below
                outputDirRoot=None,
                writeTrackSummary=False,
                writeTrackStates=False,
                writePerformance=False,
                writeCovMat=False,
                ambiVolumeFile=ambi_config,
            )
            ambi_name = "ambi_scorebased"
        else:
            addAmbiguityResolution(
                s,
                config=AmbiguityResolutionConfig(
                    maximumSharedHits=3,
                    maximumIterations=1000000,
                    nMeasurementsMin=6,
                ),
                # Disable internal ROOT writers; handled explicitly below
                outputDirRoot=None,
                writeTrackSummary=False,
                writeTrackStates=False,
                writePerformance=False,
                writeCovMat=False,
            )
            ambi_name = "ambi"

        # Optional ROOT output & performance writers for ambiguity-resolved tracks
        if ambi_root_output or ambi_finding_performance or ambi_fitting_performance:
            addTrackWriters(
                s,
                name=ambi_name,
                tracks="tracks",  # ambiguity-resolved alias
                outputDirCsv=None,
                outputDirRoot=output_dir,
                writeSummary=ambi_root_output,
                writeStates=False,
                writeFitterPerformance=ambi_fitting_performance,
                writeFinderPerformance=ambi_finding_performance,
                logLevel=LOG_LEVEL,
                writeCovMat=getattr(config, "performance_metrics", False),
            )
        
        # Add vertex fitting
        vertexing_enabled = getattr(config, 'vertexing', False)  # Default False
        readback["vertexing"] = bool(vertexing_enabled)
        if vertexing_enabled:
            # AMVF on the ambiguity-resolved tracks (the "tracks" alias at this
            # point; the truth-track collection uses its own names). The ROOT
            # ntuple writer and the truth matcher read the truth vertices under
            # "vertices_truth"; the EDM4hep converter publishes them as
            # "simvertices". The ntuple (performance_vertexing.root, tree
            # "vertexing") is what package_native_parquet turns into reco/vertices;
            # writeTrackInfo adds the per-vertex track list and weights.
            s.addWhiteboardAlias("vertices_truth", "simvertices")
            addVertexFitting(
                s,
                field,
                vertexFinder=VertexFinder.AMVF,
                writeTrackInfo=bool(getattr(config, "vertexing_write_track_info", True)),
                outputDirRoot=output_dir if getattr(config, 'output_root', True) else None,
            )
            # Vertex -> track links (v23): the ColliderML writer in the v23 sim image
            # (image/vertex_track_links) writes, per vertex, the reco/tracks track_id of each
            # attached track and its AMVF weight. Required when vertexing_track_links is set.
            # "auto" writes the links when the image ships the writer and skips them otherwise.
            links_setting = getattr(config, "vertexing_track_links", False)
            write_links = want_vertex_track_links(links_setting)
            if links_setting == "auto" and not write_links:
                # a link file of an earlier digitisation of this run (with another image) would
                # make packaging attach links that do not belong to these vertices
                (output_dir / "vertex_track_links.csv").unlink(missing_ok=True)
            if write_links:
                import importlib
                vtl = importlib.import_module("colliderml_vertex_links")
                wcfg = vtl.VertexTrackLinkWriter.Config()
                wcfg.inputVertices = "vertices"
                wcfg.inputTrackParameters = "selectedTracksParametersVertexing"
                wcfg.inputTracks = "tracks"
                wcfg.filePath = str(output_dir / "vertex_track_links.csv")
                s.addWriter(vtl.VertexTrackLinkWriter(wcfg, LOG_LEVEL))
                readback["vertex_track_link_module"] = vtl.__file__
                readback["vertex_track_link_module_sha256"] = _sha256(vtl.__file__)
    
    # Optional: write the edm4hep sim+tracks file the Pandora reco stage consumes
    # (ported from colliderml-production PR #43). After ambiguity resolution the
    # resolved ACTS tracks live under the "tracks" alias; convert them to an
    # edm4hep::Track collection ("ActsTracks") and append it onto the original ddsim
    # "events" frame (calo SimHits + MCParticles) via PodioWriter (inputFrame="events"),
    # so pandora_reco gets tracks + calo in ONE file. The metadata frames PodioWriter
    # drops (<coll>__CellIDEncoding) are restored post-run in main() (else the reco
    # stage's DDCaloDigi fails with "bad optional access"). Bz must match the ODD
    # nominal field (3 T) AND Pandora's field, or reconstructed momentum is scaled.
    want_tracks = getattr(config, "output_sim_with_tracks", False) or getattr(config, "output_event_tracks", False)
    if want_tracks and getattr(config, "reco", True):
        track_converter = EDM4hepTrackOutputConverter(
            level=LOG_LEVEL,
            inputTracks="tracks",
            outputTracks="ActsTracks",
            Bz=3 * u.T,
        )
        readback["track_converter_Bz_T"] = float(track_converter.config.Bz / u.T)
        s.addAlgorithm(track_converter)
        if getattr(config, "output_event_tracks", False):
            # Only the tracks and the event number: pandora_reco then reads the Geant4 event from
            # the Geant4 file (image/event_io), and no stage writes that event a second time.
            event_tracks = import_event_io(config, "colliderml_event_tracks")
            etcfg = event_tracks.EventTracksWriter.Config()
            etcfg.inputFrame = "events"
            etcfg.inputTracks = "ActsTracks"
            etcfg.outputPath = str(output_dir / EVENT_TRACKS_NAME)
            s.addWriter(event_tracks.EventTracksWriter(etcfg, LOG_LEVEL))
            readback["event_tracks_module_sha256"] = _sha256(event_tracks.__file__)
        else:
            s.addWriter(
                PodioWriter(
                    level=LOG_LEVEL,
                    outputPath=str(output_dir / "sim_with_tracks.root"),
                    category="events",
                    inputFrame="events",
                    collections=track_converter.collections,
                )
            )

    # Add ROOT writers for particles/simhits if requested
    if output_particles_root or output_simhits_root:
        add_root_writers(s, output_dir, field, config)

    # Optional: emit ACTS-native parquet via the Arrow plugin (PR#5410 + #5441).
    # Shard granularity is config-driven; see _arrow_writers for why the row
    # group must be set alongside it. Defaults reproduce the historical layout.
    # Downstream the postprocessing convert_all.py becomes a no-op once this
    # is validated against the legacy ROOT-based path (regression harness at
    # tests/regression/test_actsnative_vs_v1.py).
    if getattr(config, "output_parquet_arrow", False):
        from _arrow_writers import add_arrow_writers
        add_arrow_writers(
            s,
            output_dir=output_dir,
            field=field,
            tracking_geometry=trackingGeometry,
            has_reco=getattr(config, "reco", True),
            # With fitter="both" the KF collection is the one written to parquet;
            # the gx2f collection stays on the whiteboard for ROOT/perf writers.
            truth_tracks=_truth_primary(truth_track_outputs, "tracks"),
            truth_track_particle_matching=_truth_primary(
                truth_track_outputs, "matching"
            ) or "truth_track_particle_matching_kf",
            events_per_shard=getattr(config, "parquet_events_per_shard", 1000),
            events_per_row_group=getattr(config, "parquet_events_per_row_group", 1000),
            log_level=LOG_LEVEL,
        )

    # v23 (Daniel 2026-12-06, 5b): the local frame, thickness and pitch of every sensitive tracker surface, for
    # the cluster-direction columns packaging fills in reco/tracker_hits (postprocessing/utils/hit_angles.py).
    if getattr(config, "output_tracker_surfaces", False):
        from utils import tracker_surfaces
        surfaces_file = tracker_surfaces.write(trackingGeometry, oddDigiConfig, output_dir)
        logger.info("Tracker surface table: %s", surfaces_file)

    return s, readback

def add_root_writers(s, output_dir, field, config=None):
    """Add ROOT output writers to the sequencer"""
    # Control via config flags only
    output_particles_root = getattr(config, "output_particles_root", False) if config else False
    output_simhits_root = getattr(config, "output_simhits_root", False) if config else False
    write_helix_parameters = getattr(config, "write_helix_parameters", True) if config else True

    # Write tracking hits (simhits) if requested
    if output_simhits_root:
        s.addWriter(
            acts.examples.root.RootSimHitWriter(
                config=acts.examples.root.RootSimHitWriter.Config(
                    filePath=str(output_dir / "simhits.root"),
                    inputSimHits="simhits",
                ),
                level=LOG_LEVEL,
            )
        )

    # Write simulated particles if requested
    if output_particles_root:
        s.addWriter(
            acts.examples.root.RootParticleWriter(
                config=acts.examples.root.RootParticleWriter.Config(
                    filePath=str(output_dir / "particles.root"),
                    inputParticles="particles",
                    referencePoint=acts.Vector3(0.0, 0.0, 0.0),
                    bField=field,
                    writeHelixParameters=write_helix_parameters,
                ),
                level=LOG_LEVEL,
            )
        )

def _restore_metadata_frames(with_tracks, sim, logger=None):
    """Copy non-`events` frames (metadata/runs/meta) from the original ddsim file into the
    sim+tracks file ACTS's PodioWriter just wrote. PodioWriter only writes the `events`
    category, dropping the metadata frames ddsim wrote; without them the downstream reco
    stage's DDCaloDigi fails with "bad optional access" (missing <coll>__CellIDEncoding).
    Rewrites with_tracks in place via a temp file + rename. (Ported from PR #43.)"""
    from podio import root_io
    with_tracks = Path(with_tracks)
    sim = Path(sim)
    if not with_tracks.exists() or not sim.exists():
        if logger:
            logger.warning(f"metadata restore skipped (missing {with_tracks} or {sim})")
        return
    tmp_out = with_tracks.with_suffix(with_tracks.suffix + ".tmp")
    src_reader = root_io.Reader(str(with_tracks))
    src_categories = list(src_reader.categories)
    sim_reader = root_io.Reader(str(sim))
    sim_categories = list(sim_reader.categories)
    writer = root_io.Writer(str(tmp_out))
    # 1) copy everything already in the sim+tracks file (events + tracks)
    for category in src_categories:
        for frame in src_reader.get(category):
            writer.write_frame(frame, category)
    # 2) copy non-events frames from the original sim (metadata, runs, meta)
    for category in sim_categories:
        if category in src_categories:
            continue
        for frame in sim_reader.get(category):
            writer.write_frame(frame, category)
    del writer, src_reader, sim_reader  # close before rename
    os.replace(tmp_out, with_tracks)
    if logger:
        logger.info(f"restored metadata frames into {with_tracks}")


def main():
    logger = setup_logging()
    try:
        # Parse arguments and load config
        args = parse_args()
        cli_seed_string = args.seed
        config = load_config(args)
        seed_string = cli_seed_string
        seed_source = "command line --seed"
        # Historical seed replay (v23): the run's digitisation seed string from the
        # version it replaces, so digitisation random numbers are those of v20/v22.
        replay = getattr(config, "digitization_seed_replay", None)
        if replay is None and getattr(config, "digitization_seed_replay_required", False):
            raise RuntimeError("digitization_seed_replay_required but no digitization_seed_replay table")
        if replay is not None:  # an empty table is an error (replay_seed_string raises)
            from utils.seed_replay import replay_seed_string
            seed_string = replay_seed_string(replay, args.output_subdir)
            config.seed = hash_seed_string(seed_string)
            seed_source = "config digitization_seed_replay"
            logger.info(
                "Seed replay: digitisation seed string %r -> %d (replaces command-line %r)",
                seed_string, config.seed, cli_seed_string,
            )
        rnd = acts.examples.RandomNumbers(seed=config.seed)

        # Create output directory structure
        output_dir = Path(args.output)
        if args.output_subdir:
            output_dir = output_dir / args.output_subdir
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Set default input path if not specified
        input_path = args.input_file or output_dir / "edm4hep.root"
        
        # Initialize timing recorder
        timer = TimingRecorder(output_dir)
        
        # Setup and run reconstruction
        with timer.record("ACTS Reconstruction"):
            s, readback = setup_acts_reconstruction(input_path, output_dir, config, rnd, logger)
            # Written before the run so a crashed run still records its settings.
            readback.update({
                "seed_string": seed_string,
                "seed": int(config.seed),
                "seed_source": seed_source,
                "config_path": str(args.config) if args.config else None,
                "config_sha256": _sha256(args.config) if args.config else None,
                "input_file": str(input_path),
                "events": config.events,
                "threads": config.threads,
            })
            _write_json(output_dir / "digi_provenance.json", readback)
            s.run()

        # Restore metadata frames the PodioWriter dropped from sim_with_tracks.root, so the
        # downstream Pandora reco stage (DDCaloDigi) can find <coll>__CellIDEncoding.
        if (getattr(config, "output_sim_with_tracks", False) and getattr(config, "reco", True)
                and not getattr(config, "output_event_tracks", False)):
            _restore_metadata_frames(output_dir / "sim_with_tracks.root", input_path, logger)
        
        # Write timing report
        timer.write_report()
        
        logger.info("ACTS reconstruction completed successfully")
        
    except Exception as e:
        logger.error(f"Fatal error in main: {str(e)}")
        logger.error(traceback.format_exc())
        raise

if __name__ == "__main__":
    main()