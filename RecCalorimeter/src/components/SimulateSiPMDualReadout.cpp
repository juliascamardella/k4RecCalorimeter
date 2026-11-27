#include "SimulateSiPMDualReadout.h"

#include "DD4hep/Detector.h"
#include "DD4hep/Readout.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iterator>
#include <numeric>
#include <random>

DECLARE_COMPONENT(SimulateSiPMDualReadout)

namespace {
constexpr double kHc_eVnm = 1239.84198; // hc [eV*nm]
const char* kOrigName[2] = {"scint", "cheren"};
const char* kChName[2] = {"S", "C"};

// exact binomial; std::binomial_distribution is exact (rejection for large n*p)
long long binomial(std::mt19937_64& rng, long long n, double p) {
  if (n <= 0 || p <= 0.)
    return 0;
  if (p >= 1.)
    return n;
  std::binomial_distribution<long long> d(n, p);
  return d(rng);
}
} // namespace

SimulateSiPMDualReadout::SimulateSiPMDualReadout(const std::string& aName, ISvcLocator* aSvcLoc)
    : Gaudi::Algorithm(aName, aSvcLoc), m_geoSvc("GeoSvc", aName) {
  declareProperty("inputScintPhotons", m_inScint, "SIM: scintillation photons at the face (SCEPCal_MainScounts)");
  declareProperty("inputCherenPhotons", m_inCheren, "SIM: Cherenkov photons at the face (SCEPCal_MainCcounts)");
  declareProperty("outputHitsS", m_outS, "digi hits, S SiPM");
  declareProperty("outputHitsC", m_outC, "digi hits, C SiPM");
  declareProperty("outputLinksS", m_linkS, "digi S -> SIM links (weight = p.e. fraction of that origin)");
  declareProperty("outputLinksC", m_linkC, "digi C -> SIM links (weight = p.e. fraction of that origin)");
  declareProperty("truthPE_S_fromScint", m_peSs, "truth: p.e. in S from scintillation photons");
  declareProperty("truthPE_S_fromCheren", m_peSc, "truth: p.e. in S from Cherenkov photons");
  declareProperty("truthPE_C_fromScint", m_peCs, "truth: p.e. in C from scintillation photons");
  declareProperty("truthPE_C_fromCheren", m_peCc, "truth: p.e. in C from Cherenkov photons");
}

// ------------------------------------------------------------------------------------------------
SimulateSiPMDualReadout::Table SimulateSiPMDualReadout::makeTable(const std::vector<double>& x,
                                                                  const std::vector<double>& y) {
  Table t;
  for (size_t i = 0; i < x.size(); ++i)
    t.emplace_back(x[i], y[i]);
  std::sort(t.begin(), t.end());
  return t;
}

double SimulateSiPMDualReadout::interp(const Table& t, double x) {
  if (x <= t.front().first)
    return t.front().second;
  if (x >= t.back().first)
    return t.back().second;
  auto it = std::upper_bound(t.begin(), t.end(), x,
                             [](double v, const std::pair<double, double>& p) { return v < p.first; });
  auto it0 = std::prev(it);
  const double u = (x - it0->first) / (it->first - it0->first);
  return it0->second + u * (it->second - it0->second);
}

double SimulateSiPMDualReadout::average(const std::vector<double>& xIn, const std::vector<double>& wIn,
                                        bool isEnergy, const std::function<double(double)>& f) {
  const Table sp = makeTable(xIn, wIn);
  const int nStep = 20000;
  const double x0 = sp.front().first, x1 = sp.back().first;
  const double dx = (x1 - x0) / nStep;
  double num = 0., den = 0.;
  size_t j = 0;
  for (int i = 0; i <= nStep; ++i) {
    const double x = x0 + i * dx;
    while (j + 2 < sp.size() && x > sp[j + 1].first)
      ++j;
    const double u = (sp[j + 1].first > sp[j].first) ? (x - sp[j].first) / (sp[j + 1].first - sp[j].first) : 0.;
    const double w = std::max(0., sp[j].second + u * (sp[j + 1].second - sp[j].second));
    const double lambda = isEnergy ? kHc_eVnm / x : x;
    const double c = (i == 0 || i == nStep) ? 0.5 : 1.;
    num += c * w * f(lambda);
    den += c * w;
  }
  return (den > 0.) ? num / den : -1.;
}

// eps[ch][origin] = < PDE_ch(lambda) * T_ch(lambda) > over the spectrum of the origin.
// NOTE: the average of the PRODUCT, not the product of the averages.
StatusCode SimulateSiPMDualReadout::buildEfficiencies() {
  struct ChIn {
    const std::vector<double>&pdeL, &pde, &fltL, &flt;
    double ovS, ovC;
  };
  const ChIn chIn[2] = {{m_S_pdeL.value(), m_S_pde.value(), m_S_fltL.value(), m_S_flt.value(), m_S_effScint.value(),
                         m_S_effCheren.value()},
                        {m_C_pdeL.value(), m_C_pde.value(), m_C_fltL.value(), m_C_flt.value(), m_C_effScint.value(),
                         m_C_effCheren.value()}};

  const bool haveScintSpec = !m_scSpecE.value().empty();
  if (haveScintSpec && (m_scSpecE.value().size() < 2 || m_scSpecE.value().size() != m_scSpecW.value().size())) {
    error() << "scintSpectrumEnergy / scintSpectrumWeights: same size >= 2 required" << endmsg;
    return StatusCode::FAILURE;
  }
  if (m_cherLmin.value() <= 0. || m_cherLmax.value() <= m_cherLmin.value()) {
    error() << "Need 0 < cherenLambdaMin < cherenLambdaMax" << endmsg;
    return StatusCode::FAILURE;
  }
  const std::vector<double> cherE = {kHc_eVnm / m_cherLmax.value(), kHc_eVnm / m_cherLmin.value()};

  for (int ch = 0; ch < 2; ++ch) {
    const auto& in = chIn[ch];
    const bool haveFilter = !in.fltL.empty();
    if (haveFilter && (in.fltL.size() < 2 || in.fltL.size() != in.flt.size())) {
      error() << kChName[ch] << "_filterWavelength / _filterTransmission: same size >= 2 required" << endmsg;
      return StatusCode::FAILURE;
    }
    const double ov[2] = {in.ovS, in.ovC};
    const bool needTable = (ov[0] < 0. || ov[1] < 0.);
    if (needTable && (in.pdeL.size() < 2 || in.pdeL.size() != in.pde.size())) {
      error() << kChName[ch] << "_pdeWavelength / _pdeValues: same size >= 2 required" << endmsg;
      return StatusCode::FAILURE;
    }
    const Table pde = needTable ? makeTable(in.pdeL, in.pde) : Table{};
    const Table flt = haveFilter ? makeTable(in.fltL, in.flt) : Table{};
    auto f = [&](double lambda) { return interp(pde, lambda) * (haveFilter ? interp(flt, lambda) : 1.); };

    for (int o = 0; o < 2; ++o) {
      if (ov[o] >= 0.) {
        if (haveFilter) {
          error() << kChName[ch] << "_eff" << (o == kScint ? "Scint" : "Cheren")
                  << " override is not allowed together with a filter: give the spectrum instead" << endmsg;
          return StatusCode::FAILURE;
        }
        m_eff[ch][o] = ov[o];
        continue;
      }
      if (o == kScint) {
        if (!haveScintSpec) {
          error() << kChName[ch] << ": eps(scint) needs scintSpectrumEnergy/Weights or " << kChName[ch]
                  << "_effScint" << endmsg;
          return StatusCode::FAILURE;
        }
        m_eff[ch][o] = average(m_scSpecE.value(), m_scSpecW.value(), true, f);
      } else {
        m_eff[ch][o] = average(cherE, {1., 1.}, true, f); // dN/dE = const (constant n)
      }
    }
  }
  for (int ch = 0; ch < 2; ++ch)
    for (int o = 0; o < 2; ++o)
      if (!(m_eff[ch][o] >= 0. && m_eff[ch][o] <= 1.)) {
        error() << "eps[" << kChName[ch] << "][" << kOrigName[o] << "] = " << m_eff[ch][o] << " not in [0,1]"
                << endmsg;
        return StatusCode::FAILURE;
      }
  return StatusCode::SUCCESS;
}

std::unique_ptr<sipm::SiPMSensor> SimulateSiPMDualReadout::makeSensor(double signalLength,
                                                                      const std::map<std::string, double>& chPar) {
  sipm::SiPMProperties p;
  p.setSignalLength(signalLength);
  p.setSize(m_sipmSize);
  p.setDcr(m_Dcr);
  p.setXt(m_Xt);
  p.setSampling(m_sampling);
  p.setRecoveryTime(m_recovery);
  p.setPitch(m_cellPitch);
  p.setAp(m_afterpulse);
  p.setFallTimeFast(m_falltimeFast);
  p.setRiseTime(m_risetime);
  p.setSnr(m_snr);
  p.setPdeType(sipm::SiPMProperties::PdeType::kSimplePde);
  p.setPde(1.0); // PDE applied by this algorithm, before SimSiPM
  const std::map<std::string, double>* parMaps[2] = {&m_params.value(), &chPar}; // common first, then channel
  for (const auto* m : parMaps)
    for (const auto& [key, value] : *m) {
      if (key == "pde" || key == "PDE" || key == "Pde")
        warning() << "'pde' set in params: PDE would be applied twice!" << endmsg;
      p.setProperty(key, value);
    }
  info() << p << endmsg;
  return std::make_unique<sipm::SiPMSensor>(p);
}

// ------------------------------------------------------------------------------------------------
StatusCode SimulateSiPMDualReadout::initialize() {
  StatusCode sc = Gaudi::Algorithm::initialize();
  if (sc.isFailure())
    return sc;

  m_randSvc = service("RndmGenSvc", false);
  if (!m_randSvc || m_rndmFlat.initialize(m_randSvc, Rndm::Flat(0., 1.)).isFailure()) {
    error() << "Couldn't get/initialize RndmGenSvc" << endmsg;
    return StatusCode::FAILURE;
  }

  // cellID decoder: the S and C hits of the same crystal differ only by the "cherenkov" bit
  if (!m_geoSvc) {
    error() << "Unable to locate GeoSvc" << endmsg;
    return StatusCode::FAILURE;
  }
  m_decoder = m_geoSvc->getDetector()->readout(m_readoutName.value()).idSpec().decoder();
  m_cherIdx = m_decoder->index(m_cherField.value());
  m_depthIdx = m_decoder->index(m_depthField.value());

  // geometry: area fractions per depth
  const auto &aS = m_aS.value(), &aC = m_aC.value();
  if (aS.empty() || aS.size() != aC.size()) {
    error() << "areaFractionS / areaFractionC: same non-zero size (one entry per depth) required" << endmsg;
    return StatusCode::FAILURE;
  }
  for (size_t d = 0; d < aS.size(); ++d) {
    if (aS[d] < 0. || aC[d] < 0. || aS[d] + aC[d] > 1.) {
      error() << "depth " << d << ": need aS, aC >= 0 and aS + aC <= 1 (got " << aS[d] << ", " << aC[d] << ")"
              << endmsg;
      return StatusCode::FAILURE;
    }
    info() << "depth " << d << ": aS = " << aS[d] << ", aC = " << aC[d] << ", lost = " << 1. - aS[d] - aC[d]
           << endmsg;
  }

  if (buildEfficiencies().isFailure())
    return StatusCode::FAILURE;
  for (int ch = 0; ch < 2; ++ch)
    info() << "eps_" << kChName[ch] << "(scint) = " << m_eff[ch][kScint] << ", eps_" << kChName[ch]
           << "(cheren) = " << m_eff[ch][kCheren] << endmsg;
  for (size_t d = 0; d < aS.size(); ++d)
    for (int o = 0; o < 2; ++o)
      info() << "depth " << d << ", " << kOrigName[o] << " photon -> P(S p.e.) = " << aS[d] * m_eff[kS][o]
             << ", P(C p.e.) = " << aC[d] * m_eff[kC][o] << endmsg;

  // scintillation time profile
  const auto& taus = m_scintDecayTimes.value();
  const auto& fracs = m_scintDecayFractions.value();
  if (taus.empty() || taus.size() != fracs.size()) {
    error() << "scintDecayTimes / scintDecayFractions: same non-zero size required" << endmsg;
    return StatusCode::FAILURE;
  }
  const double sumFrac = std::accumulate(fracs.begin(), fracs.end(), 0.);
  if (sumFrac <= 0.) {
    error() << "scintDecayFractions must sum to a positive number" << endmsg;
    return StatusCode::FAILURE;
  }
  m_cumFractions.clear();
  double acc = 0.;
  for (double f : fracs)
    m_cumFractions.push_back(acc += f / sumFrac);
  m_cumFractions.back() = 1.;

  // sensors
  const double sigL[2] = {m_S_sigLength.value(), m_C_sigLength.value()};
  const double gateL[2] = {m_S_gateL.value(), m_C_gateL.value()};
  const std::map<std::string, double>* chPar[2] = {&m_S_params.value(), &m_C_params.value()};
  for (int ch = 0; ch < 2; ++ch) {
    const double maxT = (m_maxPeTime.value() > 0.) ? m_maxPeTime.value() : m_gateStart.value() + gateL[ch];
    if (maxT >= sigL[ch])
      warning() << kChName[ch] << ": latest p.e. time (" << maxT << " ns) >= signalLength (" << sigL[ch]
                << " ns). Increase signalLength." << endmsg;
    info() << "---- SiPM " << kChName[ch] << " ----" << endmsg;
    m_sensor[ch] = makeSensor(sigL[ch], *chPar[ch]);
  }

  for (auto& a : m_nPh)
    a = 0;
  for (auto& a : m_nPe)
    a = 0;
  for (auto& a : m_nPeOut)
    a = 0;
  return StatusCode::SUCCESS;
}

// ------------------------------------------------------------------------------------------------
StatusCode SimulateSiPMDualReadout::execute(const EventContext&) const {
  const edm4hep::SimCalorimeterHitCollection* in[2] = {m_inScint.get(), m_inCheren.get()};
  edm4hep::CalorimeterHitCollection* out[2] = {m_outS.createAndPut(), m_outC.createAndPut()};
  edm4hep::CaloHitSimCaloHitLinkCollection* lnk[2] = {m_linkS.createAndPut(), m_linkC.createAndPut()};
  edm4hep::CalorimeterHitCollection* peOut[2][2] = {{m_peSs.createAndPut(), m_peSc.createAndPut()},
                                                     {m_peCs.createAndPut(), m_peCc.createAndPut()}};

  const auto& aS = m_aS.value();
  const auto& aC = m_aC.value();
  const auto& taus = m_scintDecayTimes.value();
  const double gateL[2] = {m_S_gateL.value(), m_C_gateL.value()};
  const double sigL[2] = {m_S_sigLength.value(), m_C_sigLength.value()};
  const double scale[2] = {m_S_scaleADC.value(), m_C_scaleADC.value()};
  double maxT[2];
  for (int ch = 0; ch < 2; ++ch)
    maxT[ch] = std::min((m_maxPeTime.value() > 0.) ? m_maxPeTime.value() : m_gateStart.value() + gateL[ch], sigL[ch]);

  // group the SIM hits by crystal: key = cellID with the cherenkov bit cleared.
  // In the SIM, origin scint -> cherenkov bit 0, origin Cherenkov -> cherenkov bit 1.
  std::map<uint64_t, std::array<int, 2>> cells; // ordered -> reproducible random sequence
  for (int o = 0; o < 2; ++o) {
    for (unsigned i = 0; i < in[o]->size(); ++i) {
      uint64_t id = in[o]->at(i).getCellID();
      if (m_decoder->get(id, m_cherIdx) != static_cast<long>(o))
        ++m_nChannelMismatch;
      m_decoder->set(id, m_cherIdx, 0);
      auto it = cells.emplace(id, std::array<int, 2>{-1, -1}).first;
      if (it->second[o] >= 0)
        warning() << "duplicate SIM hit for cell " << id << " origin " << kOrigName[o] << endmsg;
      it->second[o] = static_cast<int>(i);
    }
  }

  std::vector<double> times[2];
  for (const auto& [baseID, idx] : cells) {
    const auto depth = static_cast<size_t>(m_decoder->get(baseID, m_depthIdx));
    if (depth >= aS.size()) {
      error() << "depth " << depth << " has no area fraction" << endmsg;
      return StatusCode::FAILURE;
    }

    // local engine, seeded from the Gaudi random service -> reproducible with the job seed
    const uint64_t s1 = static_cast<uint64_t>(m_rndmFlat.shoot() * 9007199254740992.); // 2^53
    const uint64_t s2 = static_cast<uint64_t>(m_rndmFlat.shoot() * 9007199254740992.);
    std::seed_seq seq{static_cast<uint32_t>(s1), static_cast<uint32_t>(s1 >> 32), static_cast<uint32_t>(s2),
                      static_cast<uint32_t>(s2 >> 32)};
    std::mt19937_64 rng(seq);
    std::uniform_real_distribution<double> flat(0., 1.);
    std::exponential_distribution<double> expo(1.);

    times[kS].clear();
    times[kC].clear();
    unsigned long long npe[2][2] = {{0, 0}, {0, 0}}; // [channel][origin], this cell
    unsigned long long nOut[2] = {0, 0};

    auto emit = [&](int ch, long long n, double t0, int o) {
      for (long long k = 0; k < n; ++k) {
        double t = t0;
        if (o == kScint) { // decay time follows the ORIGIN of the photon, not the channel
          const double u = flat(rng);
          size_t c = 0;
          while (c + 1 < m_cumFractions.size() && u > m_cumFractions[c])
            ++c;
          t += taus[c] * expo(rng);
        }
        if (t >= maxT[ch]) {
          ++nOut[ch];
          continue;
        }
        times[ch].push_back(t);
      }
    };

    for (int o = 0; o < 2; ++o) {
      if (idx[o] < 0)
        continue;
      const double pS = aS[depth] * m_eff[kS][o];
      const double pC = aC[depth] * m_eff[kC][o];
      const auto& hit = in[o]->at(idx[o]);
      for (auto c = hit.contributions_begin(); c != hit.contributions_end(); ++c) {
        const long long n = std::llround(c->getEnergy()); // photons at the face in this time bin
        if (n <= 0)
          continue;
        // multinomial (n; pS, pC, 1-pS-pC) as two chained binomials
        const long long nS = binomial(rng, n, pS);
        const long long nC = (pS < 1.) ? binomial(rng, n - nS, pC / (1. - pS)) : 0;
        m_nPh[depth * 2 + o] += n;
        npe[kS][o] += nS;
        npe[kC][o] += nC;
        emit(kS, nS, c->getTime(), o);
        emit(kC, nC, c->getTime(), o);
      }
    }
    const auto& posTruth = in[idx[kScint] >= 0 ? kScint : kCheren]->at(idx[idx[kScint] >= 0 ? kScint : kCheren]);
    for (int ch = 0; ch < 2; ++ch) {
      m_nPeOut[ch] += nOut[ch];
      for (int o = 0; o < 2; ++o) {
        m_nPe[depth * 4 + ch * 2 + o] += npe[ch][o];
        if (npe[ch][o] == 0)
          continue;
        uint64_t id = baseID;
        m_decoder->set(id, m_cherIdx, ch); // cellID of the SiPM channel
        auto h = peOut[ch][o]->create();
        h.setCellID(id);
        h.setEnergy(static_cast<float>(npe[ch][o])); // number of p.e. (NOT GeV)
        h.setPosition(posTruth.getPosition());
      }
    }

    // SiPM response, per channel
    for (int ch = 0; ch < 2; ++ch) {
      if (times[ch].empty())
        continue;
      std::sort(times[ch].begin(), times[ch].end());
      const std::vector<double> dummyWl(times[ch].size(), 1.); // already p.e., SimSiPM PDE = 1
      auto& sensor = *m_sensor[ch];
      sensor.resetState();
      sensor.addPhotons(times[ch], dummyWl);
      sensor.runEvent();
      const sipm::SiPMAnalogSignal sig = sensor.signal();
      const double integral = std::max(0., sig.integral(m_gateStart, gateL[ch], m_thres));
      const double toa = std::max(0., sig.toa(m_gateStart, gateL[ch], m_thres));
      if (integral < m_suppressionThreshold || toa > 1e6)
        continue;

      uint64_t outID = baseID;
      m_decoder->set(outID, m_cherIdx, ch); // S SiPM -> bit 0, C SiPM -> bit 1
      const auto& posHit = in[idx[kScint] >= 0 ? kScint : kCheren]->at(idx[idx[kScint] >= 0 ? kScint : kCheren]);

      auto digi = out[ch]->create();
      digi.setEnergy(integral * scale[ch]);
      digi.setEnergyError(scale[ch] * std::sqrt(integral));
      digi.setPosition(posHit.getPosition());
      digi.setCellID(outID);
      digi.setTime(toa + m_gateStart);

      const double tot = double(npe[ch][kScint] + npe[ch][kCheren]);
      for (int o = 0; o < 2; ++o) {
        if (idx[o] < 0 || npe[ch][o] == 0)
          continue;
        auto l = lnk[ch]->create();
        l.setFrom(digi);
        l.setTo(in[o]->at(idx[o]));
        l.setWeight(npe[ch][o] / tot); // fraction of the p.e. of this channel from origin o
      }
    }
  }
  return StatusCode::SUCCESS;
}

// ------------------------------------------------------------------------------------------------
StatusCode SimulateSiPMDualReadout::finalize() {
  const auto& aS = m_aS.value();
  const auto& aC = m_aC.value();
  info() << "==== SimulateSiPMDualReadout summary: p.e./photon measured (expected) ====" << endmsg;
  for (size_t d = 0; d < aS.size() && d < 2; ++d) {
    for (int o = 0; o < 2; ++o) {
      const double nph = double(m_nPh[d * 2 + o].load());
      if (nph <= 0.)
        continue;
      const double fS = m_nPe[d * 4 + kS * 2 + o].load() / nph;
      const double fC = m_nPe[d * 4 + kC * 2 + o].load() / nph;
      info() << "depth " << d << " " << std::setw(6) << kOrigName[o] << " photons " << nph << " -> S " << fS << " ("
             << aS[d] * m_eff[kS][o] << ")  C " << fC << " (" << aC[d] * m_eff[kC][o] << ")" << endmsg;
    }
    for (int ch = 0; ch < 2; ++ch) {
      const double sc = m_nPe[d * 4 + ch * 2 + kScint].load(), ce = m_nPe[d * 4 + ch * 2 + kCheren].load();
      if (sc + ce > 0.)
        info() << "depth " << d << " channel " << kChName[ch] << ": p.e. from scint " << 100. * sc / (sc + ce)
               << " %, from Cherenkov " << 100. * ce / (sc + ce) << " %" << endmsg;
    }
  }
  for (int ch = 0; ch < 2; ++ch)
    info() << "channel " << kChName[ch] << ": p.e. dropped (later than maxT) = " << m_nPeOut[ch].load() << endmsg;
  if (m_nChannelMismatch.load() > 0)
    warning() << m_nChannelMismatch.load()
              << " SIM hits with cherenkov bit != origin of their collection: check the input collections" << endmsg;
  return Gaudi::Algorithm::finalize();
}
