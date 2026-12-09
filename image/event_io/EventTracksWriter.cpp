// EventTracksWriter: write the reconstructed tracks of every event, with the event's EventHeader, to a podio file
// that holds nothing else.
//
// ActsExamples::PodioWriter with an inputFrame writes the complete Geant4 event again next to the tracks. This
// writer takes the same frame and the same track collection and writes only the named collections, so the Geant4
// event stays in its one file. The sequencer finishes events in any order: readers find an event through
// EventHeader.eventNumber (image/event_io/ColliderMLEventIO, TracksFromFile).
#include "Acts/Utilities/Logger.hpp"
#include "ActsExamples/Framework/DataHandle.hpp"
#include "ActsExamples/Framework/IWriter.hpp"

#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

#include <podio/CollectionBase.h>
#include <podio/Frame.h>
#include <podio/ROOTWriter.h>

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace colliderml {

using namespace ActsExamples;

class EventTracksWriter final : public IWriter {
 public:
  struct Config {
    std::string inputFrame = "events";
    std::string inputTracks = "ActsTracks";                // a podio collection on the whiteboard
    std::vector<std::string> keep = {"EventHeader"};       // collections of the frame written next to the tracks
    std::string category = "events";
    std::string outputPath = "acts_tracks.root";
  };

  EventTracksWriter(const Config& cfg, Acts::Logging::Level /*lvl*/) : m_cfg(cfg), m_writer(cfg.outputPath) {
    m_frame.initialize(m_cfg.inputFrame);
    m_tracks.initialize(m_cfg.inputTracks);
    m_names = m_cfg.keep;
    m_names.push_back(m_cfg.inputTracks);
  }

  std::string name() const override { return "EventTracksWriter"; }

  ProcessCode write(const AlgorithmContext& ctx) override {
    podio::Frame frame = m_frame(ctx);
    frame.put(m_tracks(ctx), m_cfg.inputTracks);
    for (const auto& n : m_names) {
      if (frame.get(n) == nullptr) {
        throw std::runtime_error("EventTracksWriter: no collection " + n + " in the event");
      }
    }
    std::lock_guard<std::mutex> lock(m_mutex);
    m_writer.writeFrame(frame, m_cfg.category, m_names);
    return ProcessCode::SUCCESS;
  }

  ProcessCode finalize() override {
    m_writer.finish();
    return ProcessCode::SUCCESS;
  }

 private:
  Config m_cfg;
  std::vector<std::string> m_names;
  ConsumeDataHandle<podio::Frame> m_frame{this, "InputFrame"};
  ConsumeDataHandle<std::unique_ptr<podio::CollectionBase>> m_tracks{this, "InputTracks"};
  std::mutex m_mutex;
  podio::ROOTWriter m_writer;
};

}  // namespace colliderml

namespace py = pybind11;

PYBIND11_MODULE(colliderml_event_tracks, m) {
  py::module_::import("acts.examples");
  using W = colliderml::EventTracksWriter;
  auto w = py::class_<W, ActsExamples::IWriter, std::shared_ptr<W>>(m, "EventTracksWriter");
  py::class_<W::Config>(w, "Config")
      .def(py::init<>())
      .def_readwrite("inputFrame", &W::Config::inputFrame)
      .def_readwrite("inputTracks", &W::Config::inputTracks)
      .def_readwrite("keep", &W::Config::keep)
      .def_readwrite("category", &W::Config::category)
      .def_readwrite("outputPath", &W::Config::outputPath);
  w.def(py::init<const W::Config&, Acts::Logging::Level>(), py::arg("config"), py::arg("level"));
}
