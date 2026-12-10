"""k4run options read after ODDreconstruction.py: which events are read, and what is written.

Reading: the Geant4 file holds the event. Only the collections the calorimeter digitisation and Pandora use are
read from it. The tracks come from K4ODD_EVENT_TRACKS_FILE (algorithm TracksFromFile, image/event_io), matched by
event number.
Writing: only what this step makes, plus the event header and the tracks. The Geant4 collections stay in the
Geant4 file: links from digitised cells point at the same positions there, and the output keeps the Geant4 file's
event order.
"""
import os

from Configurables import TracksFromFile
from k4FWCore import ApplicationMgr

CALO = ["ECalBarrelCollection", "ECalEndcapCollection", "HCalBarrelCollection", "HCalEndcapCollection"]

mgr = ApplicationMgr()
io = mgr.allConfigurables["IOSvc"]
io.CollectionNames = ["EventHeader", "MCParticles"] + CALO + [c + "Contributions" for c in CALO]
io.outputCommands = ["drop *", "keep EventHeader", "keep ActsTracks", "keep digi*", "keep Gaudi*"]

mgr.TopAlg = [
    TracksFromFile("TracksFromFile", TracksFile=os.environ["K4ODD_EVENT_TRACKS_FILE"], EventHeader=["EventHeader"],
                   OutputTracks=[os.environ.get("K4ODD_TRACK_COLLECTION", "ActsTracks")])
] + mgr.TopAlg
