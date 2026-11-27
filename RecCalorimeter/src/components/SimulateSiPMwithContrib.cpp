#include "SimulateSiPMwithContrib.h"
#include "DD4hep/DD4hepUnits.h"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <iterator>
#include <numeric>

DECLARE_COMPONENT(SimulateSiPMwithContrib)

namespace {
constexpr double kHc_eVnm = 1239.84198; // hc [eV*nm]
}

SimulateSiPMwithContrib::SimulateSiPMwithContrib(const std::string& aName, ISvcLocator* aSvcLoc)
    : Gaudi::Algorithm(aName, aSvcLoc) {

  // register DataHandles with hit collection names
  declareProperty("inputHitCollection", m_simHits, "input calo collection name");
  declareProperty("outputHitCollection", m_digiHits, "output calo collection name");
  declareProperty("outputLinkCollection", m_hitLinks, "output links collection name");
}

// Linear interpolation of the PDE table, clamped to the end values outside the table
// (same convention as the former SiPM_PDE() of SCEPCal_MainSDAction).
double SimulateSiPMwithContrib::pdeAt(double lambda_nm) const {
  const auto& tbl = m_pdeTable;
  if (lambda_nm <= tbl.front().first)
    return tbl.front().second;
  if (lambda_nm >= tbl.back().first)
    return tbl.back().second;
  auto it = std::upper_bound(tbl.begin(), tbl.end(), lambda_nm,
                             [](double val, const std::pair<double, double>& p) { return val < p.first; });
  auto it0 = std::prev(it);
  const double t = (lambda_nm - it0->first) / (it->first - it0->first);
  return it0->second + t * (it->second - it0->second);
}

// <PDE> = int PDE(x) w(x) dx / int w(x) dx, with w linearly interpolated in its own variable x
// (wavelength in nm, or energy in eV) and a fine trapezoidal integration.
double SimulateSiPMwithContrib::averagePde(const std::vector<double>& xIn, const std::vector<double>& wIn,
                                           bool isEnergy) const {
  std::vector<std::pair<double, double>> sp;
  for (size_t i = 0; i < xIn.size(); ++i)
    sp.emplace_back(xIn[i], wIn[i]);
  std::sort(sp.begin(), sp.end());

  const int nStep = 20000;
  const double x0 = sp.front().first, x1 = sp.back().first;
  const double dx = (x1 - x0) / nStep;
  double num = 0., den = 0.;
  size_t j = 0;
  for (int i = 0; i <= nStep; ++i) {
    const double x = x0 + i * dx;
    while (j + 2 < sp.size() && x > sp[j + 1].first)
      ++j;
    const double t = (sp[j + 1].first > sp[j].first) ? (x - sp[j].first) / (sp[j + 1].first - sp[j].first) : 0.;
    const double w = std::max(0., sp[j].second + t * (sp[j + 1].second - sp[j].second));
    const double lambda = isEnergy ? kHc_eVnm / x : x;
    const double c = (i == 0 || i == nStep) ? 0.5 : 1.; // trapezoid
    num += c * w * pdeAt(lambda);
    den += c * w;
  }
  return (den > 0.) ? num / den : -1.;
}

StatusCode SimulateSiPMwithContrib::initialize() {
  StatusCode sc = Gaudi::Algorithm::initialize();

  if (sc.isFailure())
    return sc;

  // Initialize random services
  m_randSvc = service("RndmGenSvc", false);

  if (!m_randSvc) {
    error() << "Couldn't get RndmGenSvc!" << endmsg;
    return StatusCode::FAILURE;
  }

  if (m_rndmExp.initialize(m_randSvc, Rndm::Exponential(1.0)).isFailure() ||
      m_rndmFlat.initialize(m_randSvc, Rndm::Flat(0., 1.)).isFailure()) {
    error() << "Couldn't initialize RndmGenSvc!" << endmsg;
    return StatusCode::FAILURE;
  }

  // ---------------- SiPM PDE (binomial thinning of the photons stored by the SIM) ----------------
  const std::string& mode = m_pdeMode.value();
  if (mode == "none") {
    m_pdeEff = 1.;
  } else if (mode == "scalar") {
    m_pdeEff = m_pdeValue.value();
  } else if (mode == "spectrum") {
    // PDE table
    const auto& wl = m_wavelen.value();
    const auto& eff = m_sipmEff.value();
    if (wl.size() < 2 || wl.size() != eff.size()) {
      error() << "wavelength and sipmEfficiency must have the same size (>= 2)" << endmsg;
      return StatusCode::FAILURE;
    }
    m_pdeTable.clear();
    for (size_t i = 0; i < wl.size(); ++i)
      m_pdeTable.emplace_back(wl[i], eff[i]);
    std::sort(m_pdeTable.begin(), m_pdeTable.end());

    // photon spectrum
    const auto& sE = m_specEnergy.value();
    const auto& sL = m_specLambda.value();
    const auto& sW = m_specWeight.value();
    if (!sE.empty() && !sL.empty()) {
      error() << "Set spectrumEnergy OR spectrumWavelength, not both" << endmsg;
      return StatusCode::FAILURE;
    }
    if (!sE.empty() || !sL.empty()) {
      const auto& sX = sE.empty() ? sL : sE;
      if (sX.size() < 2 || sX.size() != sW.size()) {
        error() << "spectrum abscissa and spectrumWeights must have the same size (>= 2)" << endmsg;
        return StatusCode::FAILURE;
      }
      m_pdeEff = averagePde(sX, sW, !sE.empty());
      info() << "PDE averaged over the given " << (sE.empty() ? "dN/dlambda" : "dN/dE") << " spectrum" << endmsg;
    } else if (m_isCherenkov) {
      // Cherenkov photons from G4Cerenkov: dN/dE ~ (1 - 1/(beta n(E))^2), flat in E for constant n
      if (m_cherenLmin.value() <= 0. || m_cherenLmax.value() <= m_cherenLmin.value()) {
        error() << "Need 0 < cherenLambdaMin < cherenLambdaMax" << endmsg;
        return StatusCode::FAILURE;
      }
      const std::vector<double> e = {kHc_eVnm / m_cherenLmax.value(), kHc_eVnm / m_cherenLmin.value()};
      m_pdeEff = averagePde(e, {1., 1.}, true);
      info() << "PDE averaged over the Cherenkov spectrum (flat in E) between " << m_cherenLmin.value() << " and "
             << m_cherenLmax.value() << " nm" << endmsg;
    } else {
      error() << "pdeMode = spectrum for scintillation needs spectrumEnergy (or spectrumWavelength) + spectrumWeights"
              << endmsg;
      return StatusCode::FAILURE;
    }
  } else {
    error() << "Unknown pdeMode '" << mode << "' (none | scalar | spectrum)" << endmsg;
    return StatusCode::FAILURE;
  }
  if (!(m_pdeEff >= 0. && m_pdeEff <= 1.)) {
    error() << "Effective PDE = " << m_pdeEff << " is not in [0,1]" << endmsg;
    return StatusCode::FAILURE;
  }
  m_applyPde = (m_pdeEff < 1.);
  info() << "pdeMode = " << mode << " -> effective PDE applied to the photons = " << m_pdeEff
         << (m_applyPde ? "" : " (no thinning)") << endmsg;

  // scintillation time profile: check and build cumulative distribution of the components
  const auto& taus = m_scintDecayTimes.value();
  const auto& fracs = m_scintDecayFractions.value();
  if (taus.empty() || taus.size() != fracs.size()) {
    error() << "scintDecayTimes and scintDecayFractions must be non-empty and have the same size" << endmsg;
    return StatusCode::FAILURE;
  }
  const double sumFrac = std::accumulate(fracs.begin(), fracs.end(), 0.);
  if (sumFrac <= 0.) {
    error() << "scintDecayFractions must sum to a positive number" << endmsg;
    return StatusCode::FAILURE;
  }
  m_cumFractions.clear();
  double acc = 0.;
  for (double f : fracs) {
    acc += f / sumFrac;
    m_cumFractions.push_back(acc);
  }
  m_cumFractions.back() = 1.; // protect against round-off
  if (!m_isCherenkov) {
    for (size_t i = 0; i < taus.size(); ++i)
      info() << "Scintillation component " << i << ": tau = " << taus[i] << " ns, fraction = " << fracs[i] / sumFrac
             << endmsg;
  }

  // initialize SiPM properties
  sipm::SiPMProperties properties;
  properties.setSignalLength(m_sigLength);
  properties.setSize(m_sipmSize);
  properties.setDcr(m_Dcr);
  properties.setXt(m_Xt);
  properties.setSampling(m_sampling);
  properties.setRecoveryTime(m_recovery);
  properties.setPitch(m_cellPitch);
  properties.setAp(m_afterpulse);
  properties.setFallTimeFast(m_falltimeFast);
  properties.setRiseTime(m_risetime);
  properties.setSnr(m_snr);
  properties.setPdeType(sipm::SiPMProperties::PdeType::kSimplePde); // this sets PDE to a single number
  properties.setPde(1.0); // PDE is applied by this algorithm (pdeMode), BEFORE SimSiPM

  // set other parameters if provided
  for (const auto& [key, value] : m_params.value()) {
    if (key == "pde" || key == "PDE" || key == "Pde")
      warning() << "'pde' set in params: the PDE is already applied by pdeMode (or in the SIM), "
                << "it will be applied twice!" << endmsg;
    properties.setProperty(key, value);
  }

  // consistency of the time windows
  const double maxT = (m_maxPeTime.value() > 0.) ? m_maxPeTime.value() : m_gateStart.value() + m_gateL.value();
  if (maxT >= m_sigLength.value())
    warning() << "Latest p.e. time considered (" << maxT << " ns) is >= signalLength (" << m_sigLength.value()
              << " ns): photo-electrons beyond the SimSiPM window will be discarded anyway. Increase signalLength."
              << endmsg;

  m_sensor = std::make_unique<sipm::SiPMSensor>(properties); // must be constructed from SiPMProperties

  info() << "SimulateSiPMwithContrib initialized (isCherenkov = " << m_isCherenkov.value() << ")" << endmsg;
  info() << properties << endmsg; // sipm::SiPMProperties has std::ostream& operator<<

  return StatusCode::SUCCESS;
}

StatusCode SimulateSiPMwithContrib::execute(const EventContext&) const {
  const edm4hep::SimCalorimeterHitCollection* scintHits = m_simHits.get();
  edm4hep::CalorimeterHitCollection* digiHits = m_digiHits.createAndPut();
  auto* links = m_hitLinks.createAndPut();

  const auto& taus = m_scintDecayTimes.value();
  const double maxT =
      std::min((m_maxPeTime.value() > 0.) ? m_maxPeTime.value() : m_gateStart.value() + m_gateL.value(),
               m_sigLength.value());

  // loop through the hits (each hit corresponds to a crystal / fibre)
  for (unsigned int idx = 0; idx < scintHits->size(); idx++) {
    const auto& scintHit = scintHits->at(idx);

    if (!scintHit.isAvailable()) {
      std::cout << "ERROR: Hit not available!" << std::endl;
      continue;
    }

    std::vector<double> vecTimes;
    std::vector<double> vecWavelens;

    unsigned long long nTot = 0, nOut = 0, nPhIn = 0, nPeKept = 0;

    // loop through the hit contributions
    for (auto contrib = scintHit.contributions_begin(); contrib != scintHit.contributions_end(); ++contrib) {

      if (!contrib->isAvailable()) {
        std::cerr << "ERROR: Hit contribution not available!" << std::endl;
        continue;
      }
      // number of photons at the SiPM face (ECAL) or of photo-electrons (HCAL, pdeMode = none):
      // stored as n x GeV in the SIM, converted back to n by the EDM4hep converter
      // (rounded, to avoid losing one with a floating-point 2.9999)
      const long long nph = std::llround(contrib->getEnergy());
      if (nph <= 0)
        continue;
      nPhIn += nph;

      // PDE: binomial thinning of the photons of this time bin -> number of photo-electrons
      long long npe = nph;
      if (m_applyPde) {
        npe = 0;
        for (long long ph = 0; ph < nph; ph++)
          if (m_rndmFlat.shoot() < m_pdeEff)
            ++npe;
      }
      nPeKept += npe;
      if (npe <= 0)
        continue;

      // prompt photon arrival time at SiPM (ns), binned in the SIM
      const double time = contrib->getTime();

      vecTimes.reserve(vecTimes.size() + npe);
      vecWavelens.reserve(vecWavelens.size() + npe);

      for (long long pe = 0; pe < npe; pe++) {
        double thisTime = time;
        // scintillation: sample the emission time for EACH p.e. from the multi-exponential profile
        if (!m_isCherenkov) {
          const double u = m_rndmFlat.shoot();
          size_t k = 0;
          while (k + 1 < m_cumFractions.size() && u > m_cumFractions[k])
            ++k;
          thisTime += taus[k] * m_rndmExp.shoot();
        }
        ++nTot;
        if (thisTime >= maxT) { // cannot contribute to the gate, and is outside the SimSiPM window
          ++nOut;
          continue;
        }
        vecTimes.push_back(thisTime);
        vecWavelens.push_back(1.); // dummy: these are already photo-electrons, SimSiPM PDE = 1
      }
    } // contrib

    m_nPeTotal += nTot;
    m_nPeOutOfWindow += nOut;
    m_nPhotonsIn += nPhIn;
    m_nPeAfterPde += nPeKept;

    if (vecTimes.empty())
      continue;

    // sort time of arrivals from shortest to longest
    std::sort(vecTimes.begin(), vecTimes.end());

    m_sensor->resetState();
    m_sensor->addPhotons(vecTimes, vecWavelens); // Sets photon times & wavelengths
    m_sensor->runEvent();                        // Runs the simulation

    // Using only analog signal (ADC conversion is still experimental)
    const sipm::SiPMAnalogSignal anaSignal = m_sensor->signal();

    // if the signal never exceeds the threshold, it will return -1.
    const double integral =
        std::max(0., anaSignal.integral(m_gateStart, m_gateL, m_thres));           // (intStart, intGate, threshold)
    const double toa = std::max(0., anaSignal.toa(m_gateStart, m_gateL, m_thres)); // (intStart, intGate, threshold)

    // Apply threshold to save digi hit.
    // By default this is a zero suppression cut, can the changed to apply 1-suppression, 2-suppression, ...
    // Note: check the sipm gain applied in SimSipm, by default it is 1.
    if (integral < m_suppressionThreshold)
      continue;

    // NOTE: I noticed very few digi hits have TOA > ms, clearly a bug to be investigated
    if (toa > 1e6)
      continue;

    auto digiHit = digiHits->create();
    digiHit.setEnergy(integral * m_scaleADC.value()); // conversion from ADC to GeV
    digiHit.setEnergyError(m_scaleADC.value() * std::sqrt(integral));
    digiHit.setPosition(scintHit.getPosition());
    digiHit.setCellID(scintHit.getCellID());
    // Toa and m_gateStart are in ns
    digiHit.setTime(toa + m_gateStart);

    auto link = links->create();
    link.setFrom(digiHit);
    link.setTo(scintHit);
  }

  return StatusCode::SUCCESS;
}

StatusCode SimulateSiPMwithContrib::finalize() {
  const auto phIn = m_nPhotonsIn.load();
  if (m_applyPde && phIn > 0)
    info() << "PDE thinning: " << m_nPeAfterPde.load() << " p.e. / " << phIn << " photons = "
           << double(m_nPeAfterPde.load()) / double(phIn) << " (expected " << m_pdeEff << ")" << endmsg;
  const auto tot = m_nPeTotal.load();
  if (tot > 0)
    info() << "Photo-electrons discarded because later than "
           << (m_maxPeTime.value() > 0. ? m_maxPeTime.value() : m_gateStart.value() + m_gateL.value())
           << " ns: " << m_nPeOutOfWindow.load() << " / " << tot << " ("
           << 100. * double(m_nPeOutOfWindow.load()) / double(tot) << " %)" << endmsg;
  return Gaudi::Algorithm::finalize();
}
