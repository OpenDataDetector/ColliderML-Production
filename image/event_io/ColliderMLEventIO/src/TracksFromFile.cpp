// TracksFromFile: the reconstructed tracks of the current event, read from a second podio file.
//
// The event loop reads the Geant4 file. This algorithm looks up the event's EventHeader.eventNumber in the tracks
// file written by colliderml::EventTracksWriter, whose events are in any order, and puts the track collection in
// the event store. A missing or repeated event number is an error.
#include "Gaudi/Property.h"
#include "k4FWCore/Transformer.h"

#include "edm4hep/EventHeaderCollection.h"
#include "edm4hep/TrackCollection.h"

#include "podio/Frame.h"
#include "podio/ROOTReader.h"

#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_map>

struct TracksFromFile final : k4FWCore::Transformer<edm4hep::TrackCollection(const edm4hep::EventHeaderCollection&)> {
  TracksFromFile(const std::string& name, ISvcLocator* svcLoc)
      : Transformer(name, svcLoc, {KeyValues("EventHeader", {"EventHeader"})},
                    {KeyValues("OutputTracks", {"ActsTracks"})}) {}

  StatusCode initialize() override {
    if (auto sc = Transformer::initialize(); sc.isFailure()) {
      return sc;
    }
    m_reader = std::make_unique<podio::ROOTReader>();
    m_reader->openFile(m_file.value());
    const unsigned n = m_reader->getEntries("events");
    for (unsigned i = 0; i < n; ++i) {
      const podio::Frame frame(m_reader->readEntry("events", i, {"EventHeader"}));
      const auto& header = frame.get<edm4hep::EventHeaderCollection>("EventHeader");
      if (header.size() != 1 || !m_entry.emplace(header[0].getEventNumber(), i).second) {
        error() << m_file.value() << ": entry " << i << " has no event number of its own" << endmsg;
        return StatusCode::FAILURE;
      }
    }
    info() << m_file.value() << ": tracks of " << n << " events" << endmsg;
    return StatusCode::SUCCESS;
  }

  edm4hep::TrackCollection operator()(const edm4hep::EventHeaderCollection& header) const override {
    const auto it = m_entry.find(header.at(0).getEventNumber());
    if (it == m_entry.end()) {
      throw std::runtime_error("TracksFromFile: event " + std::to_string(header.at(0).getEventNumber()) +
                               " is not in " + m_file.value());
    }
    const podio::Frame frame(m_reader->readEntry("events", it->second, {m_collection.value()}));
    edm4hep::TrackCollection out;
    for (const auto& t : frame.get<edm4hep::TrackCollection>(m_collection.value())) {
      out.push_back(t.clone());
    }
    return out;
  }

  Gaudi::Property<std::string> m_file{this, "TracksFile", "", "podio file with EventHeader and the tracks"};
  Gaudi::Property<std::string> m_collection{this, "FileCollection", "ActsTracks", "track collection in the file"};
  std::unique_ptr<podio::ROOTReader> m_reader;  // one event at a time: k4run runs single-threaded here
  std::unordered_map<std::uint64_t, unsigned> m_entry;
};

DECLARE_COMPONENT(TracksFromFile)
